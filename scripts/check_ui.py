"""Optional Chromium check against a running CPU ComfyUI; no model inference."""

import argparse
import asyncio
import json

from playwright.async_api import async_playwright


async def check(url, executable):
    async with async_playwright() as playwright:
        browser = await playwright.chromium.launch(executable_path=executable, headless=True,
                                                   args=['--no-sandbox'])
        try:
            page = await browser.new_page(viewport={'width': 1500, 'height': 1000})
            errors = []
            discovery_requests = []
            page.on('pageerror', lambda error: errors.append(str(error)))
            page.on('request', lambda request: discovery_requests.append(request.url)
                    if request.url.endswith('/autocaption/models') else None)
            await page.goto(url, wait_until='networkidle')
            await page.wait_for_function("window.app?.graph != null")
            await page.keyboard.press('Escape')
            await page.evaluate("app.graph.clear()")
            await page.evaluate('''() => {
                const add = name => {const node=LiteGraph.createNode(name); app.graph.add(node); return node;};
                const show=add('AutoCaptionShowText'); show.pos=[50,100]; show.setSize([400,300]);
                const captions=Array.from({length:100},(_,i)=>`caption ${i}: `+'long text '.repeat(200));
                show.onExecuted({text:captions});
                const loader=add('AutoCaptionModelLoader'); loader.pos=[500,100];
                const batch=add('AutoCaptionBatchCreatorExpanding'); batch.pos=[1000,100];
                const text=add('AutoCaptionTextList'); text.pos=[1000,450];
                window.uiCheck={show,loader,batch,text,captions,add};
            }''')
            metrics = await page.evaluate('''() => {
                const {show}=uiCheck, preview=show.widgets.find(w=>w.name==='caption_preview');
                return {size:Array.from(show.size), readonly:preview.inputEl.readOnly,
                        length:preview.value.length, count:show.widgets.filter(w=>w.name==='caption_preview').length};
            }''')
            assert metrics['size'] == [400, 300] and metrics['readonly']
            assert metrics['count'] == 1 and metrics['length'] > 200000
            await page.wait_for_timeout(300)
            scroll = await page.evaluate('''() => {const el=uiCheck.show.widgets.find(w=>w.name==='caption_preview').inputEl;
                el.scrollTop=el.scrollHeight; return {top:el.scrollTop,height:el.clientHeight};}''')
            assert scroll['top'] > 0 and 0 < scroll['height'] < 300
            restored = await page.evaluate('''() => {
                const {show,add}=uiCheck, saved=show.serialize();
                const copy=add('AutoCaptionShowText'); copy.configure({...saved, id:copy.id});
                const valid=copy.widgets.find(w=>w.name==='caption_preview').value===show.widgets.find(w=>w.name==='caption_preview').value;
                app.graph.remove(copy); return valid;
            }''')
            assert restored
            assert not discovery_requests, 'Node creation must not contact a model server.'
            # Only discovery is intercepted. This never contacts an inference backend.
            await page.route('**/autocaption/models', lambda route: route.fulfill(
                json={'models': [{'id': 'vision-a'}, {'id': 'vision-b'}]}))
            models = await page.evaluate('''async () => {
                const {loader}=uiCheck; await loader.widgets.find(w=>w.name==='Refresh models').callback();
                const model=loader.widgets.find(w=>w.name==='model');
                return {selected:model.value, choices:Array.from(model.options.values)};
            }''')
            assert models == {'selected': 'vision-a', 'choices': ['vision-a', 'vision-b']}
            assert len(discovery_requests) == 1
            # A saved, unavailable model remains usable; a failed refresh must
            # not replace either its ID or its list of choices.
            await page.evaluate("uiCheck.loader.widgets.find(w=>w.name==='model').value='saved-offline'")
            retained = await page.evaluate('''async () => {
                const {loader}=uiCheck; await loader.widgets.find(w=>w.name==='Refresh models').callback();
                const model=loader.widgets.find(w=>w.name==='model');
                return {selected:model.value, choices:Array.from(model.options.values)};
            }''')
            assert retained == {'selected': 'saved-offline', 'choices': ['saved-offline', 'vision-a', 'vision-b']}
            await page.unroute('**/autocaption/models')
            await page.route('**/autocaption/models', lambda route: route.fulfill(
                status=502, json={'error': 'Fixture unavailable'}))
            failed = await page.evaluate('''async () => {
                const {loader}=uiCheck; await loader.widgets.find(w=>w.name==='Refresh models').callback();
                const model=loader.widgets.find(w=>w.name==='model');
                return {selected:model.value, choices:Array.from(model.options.values)};
            }''')
            assert failed == retained
            growth = await page.evaluate('''async () => {
                const {batch,text}=uiCheck;
                for(let i=0;i<50;i++){text.connect(0,batch,i); await new Promise(r=>setTimeout(r,0));}
                return {count:batch.inputs.length,last:batch.inputs.at(-1).name,type:String(batch.outputs[0].type)};
            }''')
            assert growth == {'count': 50, 'last': 'inputs.input49', 'type': 'STRING'}
            reconnect = await page.evaluate('''async () => {
                const {batch,text,add}=uiCheck;
                text.disconnectOutput(0); await new Promise(r=>setTimeout(r,50));
                const empty=add('EmptyImage'); empty.connect(0,batch,0);
                await new Promise(r=>setTimeout(r,50));
                const invalid=text.connect(0,batch,1);
                return {count:batch.inputs.length,type:String(batch.outputs[0].type),rejected:!invalid};
            }''')
            assert reconnect == {'count': 2, 'type': 'IMAGE', 'rejected': True}, reconnect
            # Queue only synthetic image operations. Native previews receive the
            # actual IMAGE and MASK outputs, with no sampler or model node.
            previews = await page.evaluate('''async () => {
                app.graph.clear();
                const {add}=uiCheck;
                const empty=add('EmptyImage'), draw=add('AutoCaptionDrawAnnotations');
                const mask=add('MaskToImage'), imagePreview=add('PreviewImage'), maskPreview=add('PreviewImage');
                for(const widget of empty.widgets){if(['width','height'].includes(widget.name)) widget.value=64;}
                draw.widgets.find(w=>w.name==='text').value='{"bbox":[8,8,24,24]}';
                draw.widgets.find(w=>w.name==='coord_mode').value='absolute';
                empty.connect(0,draw,0); draw.connect(0,imagePreview,0); draw.connect(1,mask,0); mask.connect(0,maskPreview,0);
                uiCheck.previews=[imagePreview,maskPreview];
                await app.queuePrompt(0,1); return true;
            }''')
            assert previews
            await page.wait_for_function("uiCheck.previews.every(n=>n.imgs?.[0]?.naturalWidth===64)", timeout=30000)
            assert not errors, errors
            print(json.dumps({'text': metrics, 'models': models, 'autogrow': growth,
                              'saved_model_failure_preservation': 'passed', 'reconnect': reconnect,
                              'native_image_and_mask_previews': 'passed', 'browser_errors': errors}))
        finally:
            await browser.close()


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--url', default='http://127.0.0.1:8189')
    parser.add_argument('--chromium', required=True, help='Path to an installed Chromium executable.')
    arguments = parser.parse_args()
    asyncio.run(check(arguments.url, arguments.chromium))
