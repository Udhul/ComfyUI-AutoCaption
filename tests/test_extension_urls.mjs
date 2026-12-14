import assert from "node:assert/strict";
import { readFile } from "node:fs/promises";
import test from "node:test";

test("frontend dependencies resolve within the ComfyUI deployment prefix", async () => {
    for (const [file, dependencies] of [
        ["generation.js", ["app.js"]],
        ["model_loader.js", ["app.js", "api.js"]],
        ["show_text.js", ["app.js", "widgets.js"]],
    ]) {
        const source = await readFile(new URL(`../js/${file}`, import.meta.url), "utf8");
        const imports = [...source.matchAll(/^import .* from "([^"]+)";/gm)].map(match => match[1]);
        for (const prefix of ["/", "/tools/comfy/"]) {
            const moduleUrl = `https://example.test${prefix}extensions/AutoCaption/${file}`;
            assert.deepEqual(imports.map(path => new URL(path, moduleUrl).pathname),
                dependencies.map(name => `${prefix}scripts/${name}`), `${file} at ${prefix}`);
        }
    }
});
