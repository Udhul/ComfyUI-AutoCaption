import { app } from "../../scripts/app.js";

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
    if (!controls.length || app.ui.settings.getSettingValue("Comfy.Node.AlwaysShowAdvancedWidgets")) return;
    const toggle = node.addWidget("button", "Advanced", null, () => {
        node.showAdvanced = !node.showAdvanced;
        update();
        node.setSize([node.size[0], node.computeSize()[1]]);
        node.setDirtyCanvas(true, true);
    }, { serialize: false, surfaces: { canvas: "shown", vueNode: "never", panel: "never" } });
    toggle.serialize = false;
    function update() {
        toggle.label = node.showAdvanced ? "Hide advanced" : "Show advanced";
        for (const control of controls) {
            control.visibility.surfaces.canvas = node.showAdvanced ? "shown" : "never";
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

app.registerExtension({
    name: "AutoCaption.Generation",
    nodeCreated(node) {
        if (node.comfyClass === "AutoCaptionSettings") samplingSteps(node);
        if (generationNodes.has(node.comfyClass)) compactControls(node);
    },
    setup() {
        const connector = app.canvas?.linkConnector;
        connector?.events?.addEventListener("dropped-on-canvas", event => {
            const links = connector.renderLinks;
            if (links.length !== 1 || event.detail.shiftKey) return;
            const { node, fromSlot, fromReroute, toType } = links[0];
            if (node?.comfyClass !== "AutoCaptionGenerate" || toType !== "output" || fromReroute ||
                fromSlot.name !== "parameters" || fromSlot.link != null) return;
            const settings = LiteGraph.createNode("AutoCaptionSettings");
            if (!settings) return;
            event.stopImmediatePropagation();
            const graph = node.graph;
            graph.beforeChange();
            try {
                settings.pos = [event.detail.canvasX - settings.size[0], event.detail.canvasY - 14];
                graph.add(settings);
                settings.connect(0, node, node.findInputSlot("parameters"));
            } finally {
                graph.afterChange();
            }
        }, { capture: true });
    },
});
