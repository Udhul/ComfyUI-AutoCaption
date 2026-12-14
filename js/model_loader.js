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
            let models = [];
            const model = widget(node, modelName);
            const manual = widget(node, "model_override");
            function report(message, severity = "info") {
                refresh.label = "Refresh models";
                app.extensionManager?.toast?.add({severity, summary: "AutoCaption", detail: message, life: 5000});
            }
            function showCapabilities() {
                const current = models.find(item => item.id === model.value);
                const notes = ["Refresh models"];
                if (current?.vision != null) notes.push(current.vision ? "Vision" : "Text only");
                if (current?.reasoning?.length) notes.push("Reasoning " + current.reasoning.join("/"));
                refresh.label = notes.join(" · ");
            }
            const refresh = node.addWidget("button", "Refresh models", null, async () => {
                activeRequest?.abort();
                const controller = new AbortController();
                activeRequest = controller;
                const requested = settings(node, legacy);
                refresh.label = "Refreshing models…";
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
                        refresh.label = "Settings changed · Refresh models";
                        return;
                    }
                    if (!response.ok || data.error) {
                        report(data.error || "Could not list models. Check server settings.", "error");
                        return;
                    }
                    models = data.models ?? [];
                    const ids = [...new Set(models.map(item => item.id).filter(Boolean))];
                    const selected = model.value;
                    const hasSelection = selected && !PLACEHOLDERS.has(selected);
                    model.options.values = hasSelection && !ids.includes(selected) ? [selected, ...ids] : ids;
                    if (!hasSelection) model.value = ids[0] ?? placeholder;
                    if (!model.options.values.length) model.options.values = [placeholder];
                    if (!ids.length) report(legacy ? "No models listed in LM Studio." : "No models listed. Enter a manual model ID under Advanced.", "warn");
                    else if (hasSelection && !ids.includes(selected)) report("Saved model retained. Choose another model to switch.", "warn");
                    else showCapabilities();
                } catch (error) {
                    if (!controller.signal.aborted && error.name !== "AbortError") {
                        report("Could not refresh models. Check the ComfyUI connection and try again.", "error");
                    }
                } finally {
                    node.setDirtyCanvas(true, true);
                }
            }, { serialize: false });
            refresh.serialize = false;
            if (!legacy && node.setSize) node.setSize([node.size[0], node.computeSize()[1]]);
            const select = model.callback;
            model.callback = function () {
                const result = select?.apply(this, arguments);
                if (manual) manual.value = "";
                showCapabilities();
                return result;
            };
            if (manual) {
                const edit = manual.callback;
                manual.callback = function () {
                    const result = edit?.apply(this, arguments);
                    if (manual.value.trim()) model.value = manual.value.trim();
                    preserveSelection(node, modelName);
                    showCapabilities();
                    return result;
                };
            }

            const settingNames = legacy ? ["host", "port"] : ["provider", "base_url", "api_key_env", "vision_only"];
            for (const name of settingNames) {
                const input = widget(node, name);
                if (!input) continue;
                const callback = input.callback;
                input.callback = function () {
                    const result = callback?.apply(this, arguments);
                    activeRequest?.abort();
                    models = [];
                    refresh.label = "Settings changed · Refresh models";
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
            const manual = widget(this, "model_override")?.value?.trim();
            if (manual) widget(this, modelName).value = manual;
            preserveSelection(this, modelName);
            return result;
        };
    },
});
