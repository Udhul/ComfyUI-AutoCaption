import { app } from "../../scripts/app.js";
import { api } from "../../scripts/api.js";

const PLACEHOLDER = "(enter model ID)";
const PLACEHOLDERS = new Set([PLACEHOLDER, "Start LM Studio Server & Refresh", "No LLM or VLM Models Found"]);
const networkBadges = new WeakMap();

function widget(node, name) {
    return node.widgets?.find((item) => item.name === name);
}

function settings(node, legacy) {
    const allow_external = widget(node, "allow_external")?.value === true;
    if (legacy) {
        return { host: widget(node, "host")?.value ?? "127.0.0.1", port: widget(node, "port")?.value ?? 1234, allow_external };
    }
    return {
        provider: widget(node, "provider")?.value ?? "lmstudio",
        base_url: widget(node, "base_url")?.value ?? "",
        api_key_env: widget(node, "api_key_env")?.value ?? "",
        vision_only: Boolean(widget(node, "vision_only")?.value),
        allow_external,
    };
}

function destination(node, legacy, offline) {
    const values = settings(node, legacy);
    const linked = node.inputs?.some(input => input.link != null && Object.hasOwn(values, input.name));
    if (linked) return { linked: true, external: values.allow_external && !offline,
        error: "Linked settings · Refresh needs widget values" };
    const url = legacy ? `http://${values.host}:${values.port}` : values.base_url.trim();
    if (!url && ["openai", "anthropic"].includes(values.provider)) return { error: "Enter a server URL" };
    if (!url) return { label: "Local" };
    let host;
    try {
        const parsed = new URL(url);
        if (!["http:", "https:"].includes(parsed.protocol) || parsed.username || parsed.password ||
            parsed.search || parsed.hash || url.includes("\\")) return { error: "Check server URL" };
        host = parsed.hostname;
        const authority = url.split("://")[1]?.split("/")[0].toLowerCase();
        if (authority !== host && !authority?.startsWith(host + ":")) host = "";
    } catch { return { error: "Check server URL" }; }
    if (host === "localhost" || host === "[::1]" || /^127\.\d+\.\d+\.\d+$/.test(host)) return { label: "Local" };
    if (/^(10\.\d+|192\.168|172\.(1[6-9]|2\d|3[01]))\.\d+\.\d+$|^\[f[cd][0-9a-f]{2}:/.test(host)) return { label: "LAN" };
    if (offline) return { error: "External blocked by ComfyUI offline policy" };
    if (!values.allow_external) return { error: "External blocked · Enable only for a trusted URL" };
    return { label: "⚠ ONLINE", external: true };
}

function preserveSelection(node, modelName) {
    const model = widget(node, modelName);
    if (model?.value && !model.options.values.includes(model.value)) {
        model.options.values = [model.value, ...model.options.values];
    }
}

app.registerExtension({
    name: "AutoCaption.ModelDiscovery",
    nodeCreated(node) {
        if (!["AutoCaptionGenerate", "AutoCaptionInference", "AutoCaptionUnloadModel"].includes(node.comfyClass)) return;
        if (typeof LGraphBadge !== "function" || !node.badges) return;
        const unknown = new LGraphBadge({text: "Check model connection", bgColor: "#514538"});
        node.badges.push(() => networkBadges.get(node.getInputNode(0)) ?? unknown);
    },
    async beforeRegisterNodeDef(nodeType, nodeData) {
        const legacy = nodeData.name === "AutoCaptionLMStudioCaptioner";
        if (!legacy && nodeData.name !== "AutoCaptionModelLoader") return;
        const modelName = legacy ? "model_name" : "model";
        const placeholder = legacy ? "Start LM Studio Server & Refresh" : PLACEHOLDER;
        const offline = nodeData.input?.optional?.allow_external?.[1]?.autocaption_offline;

        const onNodeCreated = nodeType.prototype.onNodeCreated;
        nodeType.prototype.onNodeCreated = function () {
            const result = onNodeCreated?.apply(this, arguments);
            const node = this;
            let activeRequest;
            let models = [];
            const model = widget(node, modelName);
            const manual = widget(node, "model_override");
            const access = widget(node, "allow_external");
            const badge = typeof LGraphBadge === "function" && node.badges ? new LGraphBadge({text: "Local"}) : null;
            if (badge) {
                node.badges.push(badge);
                networkBadges.set(node, badge);
            }
            function report(message, severity = "info") {
                showCapabilities();
                app.extensionManager?.toast?.add({severity, summary: "AutoCaption", detail: message, life: 5000});
            }
            function showCapabilities() {
                const route = destination(node, legacy, offline);
                if (access) access.label = route.external ? "⚠ Sends prompts and images online" : "Allow external requests";
                if (badge) {
                    badge.text = route.linked ? (route.external ? "⚠ May send online" : "Local / LAN only")
                        : route.error ? "Blocked" : route.external ? "⚠ ONLINE" : route.label;
                    badge.bgColor = route.external ? "#a52b23" : route.error ? "#854513" : route.label === "LAN" ? "#285376" : "#205545";
                }
                if (route.error) {
                    refresh.label = route.error;
                    return;
                }
                const current = models.find(item => item.id === model.value);
                const notes = [route.label, "Refresh models"];
                if (current?.vision != null) notes.push(current.vision ? "Vision" : "Text only");
                if (current?.reasoning?.length) notes.push("Reasoning " + current.reasoning.join("/"));
                refresh.label = notes.join(" · ");
            }
            const refresh = node.addWidget("button", "Refresh models", null, async () => {
                activeRequest?.abort();
                const route = destination(node, legacy, offline);
                if (route.error) return report(route.error, "warn");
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
                        showCapabilities();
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

            const settingNames = Object.keys(settings(node, legacy));
            for (const name of settingNames) {
                const input = widget(node, name);
                if (!input) continue;
                const callback = input.callback;
                input.callback = function () {
                    const result = callback?.apply(this, arguments);
                    activeRequest?.abort();
                    models = [];
                    showCapabilities();
                    node.setDirtyCanvas(true, true);
                    return result;
                };
            }

            const onRemoved = node.onRemoved;
            node.onRemoved = function () {
                activeRequest?.abort();
                return onRemoved?.apply(this, arguments);
            };
            const configure = node.onConfigure;
            node.onConfigure = function () {
                const result = configure?.apply(this, arguments);
                const id = manual?.value?.trim();
                if (id) model.value = id;
                preserveSelection(node, modelName);
                showCapabilities();
                return result;
            };
            const connected = node.onConnectionsChange;
            node.onConnectionsChange = function () {
                const result = connected?.apply(this, arguments);
                showCapabilities();
                return result;
            };
            preserveSelection(node, modelName);
            showCapabilities();
            return result;
        };
    },
});
