import assert from "node:assert/strict";
import { readFile } from "node:fs/promises";
import test from "node:test";

let extension;
let fetchResponse;
let notice;
globalThis.__discoveryTestApp = { extensionManager: { toast: { add(value) { notice = value; } } }, registerExtension(value) { extension = value; } };
globalThis.__discoveryTestApi = { async fetchApi(...args) { return fetchResponse(...args); } };
const source = (await readFile(new URL("../js/autocaption.js", import.meta.url), "utf8"))
    .replace('import { app } from "../../scripts/app.js";', "const app = globalThis.__discoveryTestApp;")
    .replace('import { api } from "../../scripts/api.js";', "const api = globalThis.__discoveryTestApi;");
await import(`data:text/javascript;base64,${Buffer.from(source).toString("base64")}`);

class Loader {
    constructor(model = "(enter model ID)") {
        this.widgets = [
            { name: "provider", value: "lmstudio" },
            { name: "allow_external", value: false },
            { name: "base_url", value: "http://localhost:1234" },
            { name: "api_key_env", value: "LM_API_TOKEN" },
            { name: "model", value: model, options: { values: ["(enter model ID)"] } },
        ];
        this.onNodeCreated();
    }
    addWidget(type, name, value, callback, options) {
        const widget = { type, name, value, callback, options };
        this.widgets.push(widget);
        return widget;
    }
    setDirtyCanvas() {}
    onRemoved(reason) { this.removedFor = reason; return "removed"; }
    get(name) { return this.widgets.find((widget) => widget.name === name); }
    refresh() { return this.get("Refresh models").callback(); }
}
await extension.beforeRegisterNodeDef(Loader, { name: "AutoCaptionModelLoader" });

test("manual discovery preserves the saved model", async () => {
    let calls = 0;
    fetchResponse = async (url, options) => {
        calls++;
        assert.equal(url, "/autocaption/models");
        assert.deepEqual(JSON.parse(options.body), {
            provider: "lmstudio", base_url: "http://localhost:1234", api_key_env: "LM_API_TOKEN", vision_only: false, allow_external: false,
        });
        return { ok: true, async json() { return { models: [{ id: "new-model" }] }; } };
    };
    const node = new Loader("saved-model");
    assert.equal(calls, 0);
    await node.refresh();
    assert.equal(node.get("model").value, "saved-model");
    assert.deepEqual(node.get("model").options.values, ["saved-model", "new-model"]);
    assert.match(notice.detail, /Saved model retained/);
    assert.equal(node.get("Refresh models").serialize, false);
});

test("response for old settings cannot replace current choices", async () => {
    let resolve;
    fetchResponse = () => new Promise((done) => { resolve = done; });
    const node = new Loader("saved");
    const pending = node.refresh();
    node.get("provider").value = "openai";
    resolve({ ok: true, async json() { return { models: [{ id: "stale" }] }; } });
    await pending;
    assert.equal(node.get("model").value, "saved");
    assert.equal(node.get("model").options.values.includes("stale"), false);
    assert.match(node.get("Refresh models").label, /Local.*Refresh models/);
});

test("superseded requests cannot overwrite a newer model list", async (t) => {
    for (const lateFailure of [false, true]) await t.test(lateFailure ? "late error" : "late success", async () => {
        let settleOld, oldSignal;
        fetchResponse = (url, { signal }) => new Promise((resolve, reject) => {
            oldSignal = signal;
            settleOld = () => lateFailure
                ? reject(new Error("late transport or decoding failure"))
                : resolve({ ok: true, async json() { return { models: [{ id: "stale" }] }; } });
        });
        const node = new Loader();
        const first = node.refresh();
        fetchResponse = async () => ({ ok: true, async json() { return { models: [{ id: "current", vision: true, reasoning: ["off", "on"] }] }; } });
        await node.refresh();
        assert.equal(oldSignal.aborted, true);
        settleOld();
        await first;
        assert.equal(node.get("model").value, "current");
        assert.deepEqual(node.get("model").options.values, ["current"]);
        assert.match(node.get("Refresh models").label, /Vision.*off\/on/);
    });
});

test("removing a node aborts discovery and preserves its existing removal hook", async () => {
    let finish, signal;
    fetchResponse = (url, options) => new Promise((resolve) => {
        signal = options.signal;
        finish = resolve;
    });
    const node = new Loader("saved");
    const pending = node.refresh();
    const choices = [...node.get("model").options.values];
    assert.equal(node.onRemoved("deleted"), "removed");
    assert.equal(node.removedFor, "deleted");
    assert.equal(signal.aborted, true);
    finish({ ok: true, async json() { return { models: [{ id: "late" }] }; } });
    await pending;
    assert.deepEqual(node.get("model").options.values, choices);
});

test("automatic refresh uses the final loopback settings and never follows an edit off-machine", async () => {
    const calls = [];
    fetchResponse = async (_, { body }) => {
        calls.push(JSON.parse(body));
        return Response.json({ models: [{ id: "local" }] });
    };
    for (const url of ["http://localhost:9000", "http://192.168.1.50", "https://models.example.invalid"]) {
        const node = new Loader();
        node.graph = {};
        node.onAdded();
        node.get("allow_external").value = true;
        node.get("base_url").value = url;
        node.get("base_url").callback();
    }
    await new Promise(resolve => setTimeout(resolve, 500));
    assert.deepEqual(calls.map(c => [c.base_url, c.allow_external]), [["http://localhost:9000", false]]);
});

test("external destinations are visible and require explicit consent before refresh", async () => {
    let calls = 0;
    fetchResponse = async () => {
        calls++;
        return { ok: true, async json() { return { models: [{ id: "saved" }] }; } };
    };
    const node = new Loader("saved");
    node.get("base_url").value = "https://example.invalid";
    node.get("base_url").callback();
    await node.refresh();
    assert.equal(calls, 0);
    assert.match(node.get("Refresh models").label, /blocked/);
    node.get("allow_external").value = true;
    node.get("allow_external").callback();
    assert.match(node.get("allow_external").label, /prompts and images online/);
    await node.refresh();
    assert.equal(calls, 1);
    assert.match(node.get("Refresh models").label, /ONLINE/);
});

test("loading a workflow restores an ID absent from initial options", () => {
    const node = new Loader();
    node.get("model").value = "restored";
    node.onConfigure();
    assert.equal(node.get("model").options.values.includes("restored"), true);
});

test("legacy refresh uses its endpoint and preserves type labels", async () => {
    class LegacyLoader {
        constructor() {
            this.widgets = [
                { name: "host", value: "localhost" },
                { name: "port", value: 1235 },
                { name: "model_name", value: "Start LM Studio Server & Refresh", options: { values: [] } },
            ];
            this.onNodeCreated();
        }
    }
    for (const method of ["addWidget", "setDirtyCanvas", "get", "refresh"]) LegacyLoader.prototype[method] = Loader.prototype[method];
    await extension.beforeRegisterNodeDef(LegacyLoader, { name: "AutoCaptionLMStudioCaptioner" });
    fetchResponse = async (url, options) => {
        assert.equal(url, "/autocaption/legacy-models");
        assert.deepEqual(JSON.parse(options.body), { host: "localhost", port: 1235, allow_external: false });
        return { ok: true, async json() { return { models: [{ id: "vision [vlm]" }] }; } };
    };
    const node = new LegacyLoader();
    await node.refresh();
    assert.equal(node.get("model_name").value, "vision [vlm]");
});
