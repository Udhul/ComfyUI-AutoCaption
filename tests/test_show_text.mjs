import assert from "node:assert/strict";
import { readFile } from "node:fs/promises";
import test from "node:test";

let extension;
globalThis.__showTextApp = { registerExtension(value) { extension = value; } };
globalThis.__showTextWidgets = {
    STRING(node, name) {
        const widget = { name, inputEl: { style: {} } };
        node.widgets.push(widget);
        return { widget };
    },
};
const source = (await readFile(new URL("../js/show_text.js", import.meta.url), "utf8"))
    .replace('import { app } from "../../scripts/app.js";', "const app = globalThis.__showTextApp;")
    .replace('import { ComfyWidgets } from "../../scripts/widgets.js";', "const ComfyWidgets = globalThis.__showTextWidgets;");
await import(`data:text/javascript;base64,${Buffer.from(source).toString("base64")}`);

class ShowText {
    constructor() {
        this.widgets = [];
        this.properties = {};
        this.size = [300, 220];
        this.onNodeCreated();
    }
    setSize(value) { this.size = value; }
    setDirtyCanvas() {}
}
await extension.beforeRegisterNodeDef(ShowText, { name: "AutoCaptionShowText" });

test("long batches use one scrollable, readonly widget", () => {
    const node = new ShowText();
    const captions = Array.from({ length: 100 }, (_, i) => `caption ${i}`);
    node.onExecuted({ text: captions });
    assert.equal(node.widgets.length, 1);
    assert.equal(node.widgets[0].inputEl.readOnly, true);
    assert.equal(node.widgets[0].inputEl.style.overflow, "auto");
    assert.equal(node.widgets[0].serialize, false);
    assert.match(node.widgets[0].value, /\[99\]\ncaption 99/);
    assert.deepEqual(node.widgets[0].value.match(/caption \d+/g), captions);
    assert.deepEqual(node.properties.stored_text, captions);
    assert.deepEqual(node.size, [300, 220]);
    node.onExecuted({ text: ["replacement"] });
    assert.equal(node.widgets.length, 1);
    assert.equal(node.widgets[0].value, "replacement");
});

test("saved text restores without changing the user's size", () => {
    const original = new ShowText();
    original.onExecuted({ text: ["multi\nline", "고양이"] });
    const node = new ShowText();
    node.properties = JSON.parse(JSON.stringify(original.properties));
    node.size = [400, 100];
    node.onConfigure();
    assert.equal(node.widgets[0].value, "[0]\nmulti\nline\n\n[1]\n고양이");
    assert.deepEqual(node.size, [400, 100]);
});

test("older per-caption widgets are removed with their cleanup hooks", () => {
    let removed = 0;
    const node = Object.create(ShowText.prototype);
    node.widgets = [
        { name: "text" },
        { name: "item_0", onRemove() { removed++; } },
        { name: "item_1", onRemove() { removed++; } },
    ];
    node.properties = { stored_text: ["old one", "old two"] };
    node.size = [300, 220];
    node.onNodeCreated();
    assert.equal(removed, 2);
    assert.deepEqual(node.widgets.map((widget) => widget.name), ["text", "caption_preview"]);
    assert.match(node.widgets[1].value, /old two/);
});

test("an empty result clears both the preview and persisted text", () => {
    const node = new ShowText();
    node.onExecuted({ text: ["old response"] });
    node.onExecuted({ text: [] });
    assert.equal(node.widgets[0].value, "");
    assert.deepEqual(node.properties.stored_text, []);
    node.onConfigure();
    assert.equal(node.widgets[0].value, "");
});
