import { app } from "../../scripts/app.js";
import { api } from "../../scripts/api.js";

const generationNodes = new Set(["AutoCaptionModelLoader", "AutoCaptionGenerate", "AutoCaptionSettings"]);

// Skip the gap between the provider-default sentinel and the first valid value.
function samplingSteps(node) {
    for (const widget of node.widgets) {
        const { min, step2 } = widget.options ?? {};
        if (widget.type !== "number" || !(min < 0 && step2 < 1)) continue;
        const change = widget.callback;
        widget.callback = function (value, ...args) {
            if (value > min && value < min + 1) value = value < min + 0.5 ? min + 1 : min;
            return change.call(this, value, ...args);
        };
    }
}

// Classic canvas shows advanced widgets even when the Vue node hides them.
function compactControls(node) {
    const controls = node.widgets.filter(w => w.advanced && w.visibility?.surfaces?.canvas === "shown");
    if (!controls.length) return;
    const always = app.ui.settings.getSettingValue("Comfy.Node.AlwaysShowAdvancedWidgets");
    const toggle = !always && node.addWidget("button", "Advanced", null, () => {
        node.showAdvanced = !node.showAdvanced;
        update();
        node.setSize([node.size[0], node.computeSize()[1]]);
        node.setDirtyCanvas(true, true);
    }, { serialize: false, surfaces: { canvas: "shown", vueNode: "never", panel: "never" } });
    if (toggle) toggle.serialize = false;
    for (const name of ["lifecycle", "on_error"]) {
        const input = widget(node, name);
        if (!input) continue;
        const change = input.callback;
        input.callback = function () {
            const result = change?.apply(this, arguments);
            update();
            node.setSize([node.size[0], node.computeSize()[1]]);
            return result;
        };
    }
    function update() {
        if (toggle) toggle.label = node.showAdvanced ? "Hide advanced" : "Show advanced";
        for (const control of controls) {
            let visible = always || node.showAdvanced;
            if (control.name === "fallback_text") visible &&= widget(node, "on_error").value === "continue";
            if (control.name === "load_options" && !control.value) visible &&= widget(node, "lifecycle").value === "managed";
            control.visibility.surfaces.canvas = visible ? "shown" : "never";
        }
    }
    update();
    node.setSize([node.size[0], node.computeSize()[1]]);
    const configure = node.onConfigure;
    node.onConfigure = function () {
        const result = configure?.apply(this, arguments);
        update();
        return result;
    };
}

const PLACEHOLDER = "(enter model ID)";
const PLACEHOLDERS = new Set([PLACEHOLDER, "Start LM Studio Server & Refresh", "No LLM or VLM Models Found"]);
const networkBadges = new WeakMap();
const localProviders = new Set(["lmstudio", "ollama", "openai_compatible"]);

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
    let url = legacy ? `http://${values.host}:${values.port}` : values.base_url.trim();
    if (!url && ["openai", "anthropic"].includes(values.provider)) return { error: "Enter a server URL" };
    if (!url) return { label: "Local" };
    if (localProviders.has(values.provider) && /^(localhost|127\.0\.0\.1|\[::1\])(?::[0-9]+)?(?:\/.*)?$/i.test(url)) {
        url = "http://" + url;
    }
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

function modelDetails(node) {
    return node.addCustomWidget({
        type: "autocaption_details", name: "model details", value: "", serialize: false,
        options: { serialize: false, socketless: true },
        computeSize: width => [width, 18],
        draw(ctx, _, width, y, height) {
            ctx.save();
            ctx.font = "12px sans-serif";
            ctx.fillStyle = LiteGraph.WIDGET_TEXT_COLOR;
            ctx.textAlign = "center";
            ctx.textBaseline = "middle";
            ctx.fillText(this.value, width / 2, y + height / 2, width - 32);
            ctx.restore();
        },
    });
}

function preserveSelection(node, modelName) {
    const model = widget(node, modelName);
    if (model?.value && !model.options.values.includes(model.value)) {
        model.options.values = [model.value, ...model.options.values];
    }
}

const textTargets = [
    "PreviewAny", "AutoCaptionShowText", "AutoCaptionJSONExtract", "AutoCaptionTextAdder",
    "AutoCaptionTextReplacer", "AutoCaptionTextJoiner", "AutoCaptionTextList", "AutoCaptionTextCondition",
    "AutoCaptionPrintText",
];

function connectSuggestion(type, node, slot, event, upstream) {
    const graph = node.graph;
    if (!graph) return;
    const added = LiteGraph.createNode(type);
    if (!added) return;
    graph.beforeChange();
    try {
        added.pos = [event.canvasX - (upstream ? added.size[0] : 0), event.canvasY - 14];
        graph.add(added);
        if (upstream) added.connect(0, node, node.findInputSlot(slot.name));
        else node.connect(node.findOutputSlot(slot.name), added, type === "AutoCaptionTextAdder" ? added.findInputSlot("text") : 0);
    } finally {
        graph.afterChange();
    }
}

function suggestNodes(menu, { nodeTo, nodeFrom, slotTo, slotFrom, e, afterRerouteId }) {
    const node = nodeTo ?? nodeFrom;
    if (!["AutoCaptionGenerate", "AutoCaptionInference"].includes(node?.comfyClass) ||
        !menu?.addItem || !menu.root || !e || afterRerouteId != null) return;
    const slot = slotTo ?? slotFrom;
    const title = menu.root.querySelector(".litemenu-title");
    if (nodeTo && slot?.name === "model_proxy") {
        if (title) title.textContent = "Model Connection";
        const model = menu.root.querySelector('[data-value="AutoCaptionModelLoader"]');
        if (model) model.textContent = "Model Connection";
        return;
    }
    if (nodeTo ? slot?.name !== "parameters" : !["result", "thinking", "status"].includes(slot?.name)) return;
    if (title && nodeTo) title.textContent = "Generation Settings | STRING";
    const types = nodeTo ? ["AutoCaptionSettings"] : textTargets;
    const entries = Array.from(menu.root.querySelectorAll(".litemenu-entry"));
    const divider = entries.findLastIndex(item => item.classList.contains("separator"));
    const before = entries.slice(divider + 1).find(item => !types.includes(item.value) && (!nodeTo || item.value !== "Reroute"));
    for (const type of types) {
        const definition = LiteGraph.registered_node_types[type];
        if (!definition) continue;
        entries.find(item => item.value === type)?.remove();
        const label = type === "AutoCaptionShowText" ? "AutoCaption Show Text" : definition.title;
        const item = menu.addItem(label, { callback: () => connectSuggestion(type, node, slot, e, !!nodeTo) });
        before?.before(item);
    }
    const bounds = menu.root.getBoundingClientRect();
    if (bounds.bottom > window.innerHeight) menu.root.style.top = Math.max(0, window.innerHeight - bounds.height - 8) + "px";
}

function restoreControls(node) {
    const configure = node.configure;
    node.configure = function (data, ...args) {
        const values = data.widgets_values;
        if (Array.isArray(values) && !data.widgets_values_named) {
            // Positional saves can contain a dynamic child and the original min P order.
            const names = node.widgets.filter(w => w.serialize !== false && !w.name.includes(".")).map(w => w.name);
            if (node.comfyClass === "AutoCaptionTextAdder") {
                // Older workflows saved text before prefix.
                if (data.inputs?.[0]?.name !== "prefix") names.splice(0, 2, "text", "prefix");
            } else if (node.comfyClass === "AutoCaptionSettings") {
                if (["text", "json_schema"].includes(values[5])) {
                    names.splice(names.indexOf("min_p"), 1);
                    names.splice(names.indexOf("output") + 1, 0, "min_p");
                }
                const index = names.indexOf("output");
                if (values[index] === "json_schema") names.splice(index + 1, 0, "output.schema");
            } else {
                const index = names.indexOf("comfy_memory");
                if (["free target VRAM", "Set free VRAM target"].includes(values[index])) {
                    names.splice(index + 1, 0, "comfy_memory.free_gib");
                }
            }
            data = { ...data, widgets_values_named: Object.fromEntries(values.map((v, i) => [names[i], v])) };
        }
        return configure.call(this, data, ...args);
    };
}

app.registerExtension({
    name: "AutoCaption.Controls",
    setup() {
        const canvas = app.canvas;
        const showMenu = canvas?.showConnectionMenu;
        if (!showMenu) return;
        canvas.showConnectionMenu = function (options) {
            const menu = showMenu.apply(this, arguments);
            suggestNodes(menu, options);
            return menu;
        };
        const connector = canvas.linkConnector;
        connector?.events?.addEventListener("dropped-on-canvas", event => {
            if (event.detail.shiftKey || connector.renderLinks.length !== 1 ||
                app.ui.settings.getSettingValue("Comfy.LinkRelease.Action") !== "search box") return;
            const { node, fromSlot, fromReroute, toType } = connector.renderLinks[0];
            if (node?.comfyClass !== "AutoCaptionGenerate" || toType !== "output" || fromReroute ||
                fromSlot.name !== "parameters" || fromSlot.link != null) return;
            event.stopImmediatePropagation();
            connectSuggestion("AutoCaptionSettings", node, fromSlot, event.detail, true);
        }, { capture: true });
    },
    nodeCreated(node) {
        if (node.comfyClass === "AutoCaptionSettings") {
            samplingSteps(node);
            const minP = widget(node, "min_p");
            node.widgets.splice(node.widgets.indexOf(minP), 1);
            node.widgets.splice(node.widgets.indexOf(widget(node, "top_p")) + 1, 0, minP);
            restoreControls(node);
        }
        if (["AutoCaptionModelLoader", "AutoCaptionTextAdder"].includes(node.comfyClass)) restoreControls(node);
        if (generationNodes.has(node.comfyClass)) compactControls(node);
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
            let activeRequest, timer, automaticModel;
            const memory = widget(node, "comfy_memory");
            const oldPolicies = memory?.options.values.slice(3);
            function labelMemory() {
                const target = widget(node, "comfy_memory.free_gib");
                if (target) target.label = "Target free VRAM (GiB)";
            }
            if (memory) {
                memory.options.values = memory.options.values.slice(0, 3);
                const change = memory.callback;
                memory.callback = function () {
                    const result = change?.apply(this, arguments);
                    labelMemory();
                    return result;
                };
            }
            let models = [];
            const model = widget(node, modelName);
            const manual = widget(node, "model_override");
            const access = widget(node, "allow_external");
            const badge = typeof LGraphBadge === "function" && node.badges ? new LGraphBadge({text: "Local"}) : null;
            if (badge) {
                node.badges.push(badge);
                networkBadges.set(node, badge);
            }
            function report(message, severity) {
                app.extensionManager?.toast?.add({severity, summary: "AutoCaption", detail: message, life: 5000});
            }
            function showCapabilities(message) {
                const route = destination(node, legacy, offline);
                if (access) access.label = route.external ? "⚠ Sends prompts and images online" : "Allow external requests";
                if (badge) {
                    badge.text = route.linked ? (route.external ? "⚠ May send online" : "Local / LAN only")
                        : route.error ? "Blocked" : route.external ? "⚠ ONLINE" : route.label;
                    badge.bgColor = route.external ? "#a52b23" : route.error ? "#854513" : route.label === "LAN" ? "#285376" : "#205545";
                }
                const current = models.find(item => item.id === model.value);
                const notes = [];
                if (current?.vision != null) notes.push(current.vision ? "Vision" : "Text only");
                if (current?.reasoning?.length) notes.push("Reasoning " + current.reasoning.join(" / "));
                if (!notes.length && current) notes.push(models.length === 1 ? "1 model available" : models.length + " models available");
                const hint = PLACEHOLDERS.has(model.value) ? "Refresh to list available models" : "Refresh for model details";
                details.value = route.error || message || notes.join(" · ") || hint;
                details.tooltip = details.value;
                node.setDirtyCanvas(true, true);
            }
            function scheduleRefresh() {
                clearTimeout(timer);
                activeRequest?.abort();
                if (legacy || !node.graph) return;
                timer = setTimeout(() => {
                    if (!node.graph || destination(node, false, offline).label !== "Local") return;
                    const { provider } = settings(node, false);
                    if (localProviders.has(provider)) refreshModels(true);
                }, 400);
            }
            async function refreshModels(automatic = false) {
                clearTimeout(timer);
                activeRequest?.abort();
                const route = destination(node, legacy, offline);
                if (route.error) return report(route.error, "warn");
                const controller = new AbortController();
                activeRequest = controller;
                const requested = settings(node, legacy);
                function failed(message) {
                    if (!automatic) report(message, "error");
                    showCapabilities("Unable to refresh · Check server settings");
                }
                showCapabilities("Checking available models…");
                try {
                    const response = await api.fetchApi(legacy ? "/autocaption/legacy-models" : "/autocaption/models", {
                        method: "POST",
                        headers: { "Content-Type": "application/json" },
                        body: JSON.stringify(automatic ? { ...requested, allow_external: false } : requested),
                        signal: controller.signal,
                    });
                    const data = await response.json();
                    if (controller.signal.aborted) return;
                    if (JSON.stringify(requested) !== JSON.stringify(settings(node, legacy))) {
                        showCapabilities();
                        return;
                    }
                    if (!response.ok || data.error) {
                        failed(data.error || "Could not list models. Check server settings.");
                        return;
                    }
                    models = data.models ?? [];
                    const ids = [...new Set(models.map(item => item.id).filter(Boolean))];
                    const selected = model.value;
                    const hasSelection = selected && !PLACEHOLDERS.has(selected) && selected !== automaticModel;
                    model.options.values = hasSelection && !ids.includes(selected) ? [selected, ...ids] : ids;
                    if (!hasSelection) {
                        model.value = ids[0] ?? placeholder;
                        automaticModel = model.value;
                    }
                    if (!model.options.values.length) model.options.values = [placeholder];
                    if (!ids.length) showCapabilities(legacy ? "No models listed" : "No models listed · Enter an ID under Advanced");
                    else if (hasSelection && !ids.includes(selected)) showCapabilities("Saved model retained · Not in this list");
                    else showCapabilities();
                } catch (error) {
                    if (!controller.signal.aborted && error.name !== "AbortError") {
                        failed("Could not refresh models. Check the ComfyUI connection and try again.");
                    }
                }
            }
            const refresh = node.addWidget("button", "Refresh models", null, () => refreshModels(), { serialize: false });
            refresh.serialize = false;
            const details = modelDetails(node);
            refresh.tooltip = "Update the model selector. Loopback servers refresh automatically. Other servers require a click.";
            if (!legacy) {
                node.widgets.splice(node.widgets.indexOf(refresh), 2);
                node.widgets.splice(node.widgets.indexOf(model) + 1, 0, refresh, details);
                if (node.setSize) node.setSize([node.size[0], node.computeSize()[1]]);
            }
            const select = model.callback;
            model.callback = function () {
                const result = select?.apply(this, arguments);
                automaticModel = undefined;
                if (manual) manual.value = "";
                showCapabilities();
                return result;
            };
            if (manual) {
                const edit = manual.callback;
                manual.callback = function () {
                    const result = edit?.apply(this, arguments);
                    automaticModel = undefined;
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
                    models = [];
                    model.options.values = [model.value || placeholder];
                    scheduleRefresh();
                    showCapabilities();
                    return result;
                };
            }

            const onAdded = node.onAdded;
            node.onAdded = function () {
                const result = onAdded?.apply(this, arguments);
                if (PLACEHOLDERS.has(model.value)) scheduleRefresh();
                return result;
            };
            const onRemoved = node.onRemoved;
            node.onRemoved = function () {
                clearTimeout(timer);
                activeRequest?.abort();
                return onRemoved?.apply(this, arguments);
            };
            const configure = node.onConfigure;
            node.onConfigure = function () {
                const result = configure?.apply(this, arguments);
                clearTimeout(timer);
                automaticModel = undefined;
                if (memory) {
                    const index = oldPolicies.indexOf(memory.value);
                    if (index >= 0) memory.value = memory.options.values[index];
                    labelMemory();
                }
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
