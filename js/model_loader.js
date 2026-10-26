import { app } from "../../scripts/app.js";
import { api } from "../../scripts/api.js";

const PLACEHOLDER = "(enter model ID)";
const PLACEHOLDERS = new Set([PLACEHOLDER, "Start LM Studio Server & Refresh", "No LLM or VLM Models Found"]);

function widget(node, name) {
    return node.widgets?.find((item) => item.name === name);
}

function settings(node, legacy) {
    if (legacy) {
        return { host: widget(node, "host")?.value ?? "127.0.0.1", port: widget(node, "port")?.value ?? 1234 };
    }
    return {
        provider: widget(node, "provider")?.value ?? "lmstudio",
        base_url: widget(node, "base_url")?.value ?? "",
        api_key_env: widget(node, "api_key_env")?.value ?? "",
        vision_only: Boolean(widget(node, "vision_only")?.value),
    };
}

function preserveSelection(node, modelName) {
    const model = widget(node, modelName);
    if (model?.value && !model.options.values.includes(model.value)) {
        model.options.values = [model.value, ...model.options.values];
    }
}

app.registerExtension({
    name: "AutoCaption.ModelDiscovery",
    async beforeRegisterNodeDef(nodeType, nodeData) {
        const legacy = nodeData.name === "AutoCaptionLMStudioCaptioner";
        if (!legacy && nodeData.name !== "AutoCaptionModelLoader") return;
        const modelName = legacy ? "model_name" : "model";
        const placeholder = legacy ? "Start LM Studio Server & Refresh" : PLACEHOLDER;

        const onNodeCreated = nodeType.prototype.onNodeCreated;
        nodeType.prototype.onNodeCreated = function () {
            const result = onNodeCreated?.apply(this, arguments);
            const node = this;
            let activeRequest;
            const refresh = node.addWidget("button", "Refresh models", null, async () => {
                activeRequest?.abort();
                const controller = new AbortController();
                activeRequest = controller;
                const requested = settings(node, legacy);
                status.value = "Loading model list…";
                node.setDirtyCanvas(true, true);
                try {
                    const response = await api.fetchApi(legacy ? "/autocaption/legacy-models" : "/autocaption/models", {
                        method: "POST",
                        headers: { "Content-Type": "application/json" },
                        body: JSON.stringify(requested),
                        signal: controller.signal,
                    });
                    const data = await response.json();
                    if (controller.signal.aborted) return;
                    if (JSON.stringify(requested) !== JSON.stringify(settings(node, legacy))) {
                        status.value = "Settings changed. Refresh models again.";
                        return;
                    }
                    if (!response.ok || data.error) {
                        status.value = data.error || "Could not list models. Check server settings.";
                        return;
                    }
                    const model = widget(node, modelName);
                    const ids = [...new Set((data.models ?? []).map((item) => item.id).filter(Boolean))];
                    if (!model) return;
                    const selected = model.value;
                    const hasSelection = selected && !PLACEHOLDERS.has(selected);
                    model.options.values = hasSelection && !ids.includes(selected) ? [selected, ...ids] : ids;
                    if (!hasSelection) model.value = ids[0] ?? placeholder;
                    if (!model.options.values.length) model.options.values = [placeholder];
                    status.value = ids.length
                        ? `${ids.length} models available${hasSelection && !ids.includes(selected) ? "; saved selection retained" : ""}.`
                        : legacy ? "No models listed. Download an LLM or VLM in LM Studio." : "No models listed. Enter a model ID manually.";
                } catch (error) {
                    if (!controller.signal.aborted && error.name !== "AbortError") {
                        status.value = "Could not refresh models. Check the ComfyUI connection and try again.";
                    }
                } finally {
                    node.setDirtyCanvas(true, true);
                }
            }, { serialize: false });
            refresh.serialize = false;
            const status = node.addWidget("text", "Model list", legacy ? "Refresh models from LM Studio." : "Refresh models or enter a model ID.", () => {}, { serialize: false });
            status.serialize = false;
            status.disabled = true;

            const settingNames = legacy ? ["host", "port"] : ["provider", "base_url", "api_key_env", "vision_only"];
            for (const name of settingNames) {
                const input = widget(node, name);
                if (!input) continue;
                const callback = input.callback;
                input.callback = function () {
                    const result = callback?.apply(this, arguments);
                    activeRequest?.abort();
                    status.value = "Settings changed. Refresh models again.";
                    node.setDirtyCanvas(true, true);
                    return result;
                };
            }

            const onRemoved = node.onRemoved;
            node.onRemoved = function () {
                activeRequest?.abort();
                return onRemoved?.apply(this, arguments);
            };
            preserveSelection(node, modelName);
            return result;
        };

        const onConfigure = nodeType.prototype.onConfigure;
        nodeType.prototype.onConfigure = function () {
            const result = onConfigure?.apply(this, arguments);
            preserveSelection(this, modelName);
            return result;
        };
    },
});
