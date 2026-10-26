import { app } from "../../scripts/app.js";
import { ComfyWidgets } from "../../scripts/widgets.js";

app.registerExtension({
    name: "AutoCaption.ShowText",
    async beforeRegisterNodeDef(nodeType, nodeData) {
        if (nodeData.name !== "AutoCaptionShowText") return;

        function display(node, values) {
            const texts = Array.isArray(values) ? values.map(String) : [String(values ?? "")];
            node.properties ??= {};
            node.properties.stored_text = texts;
            let preview = node.widgets?.find((widget) => widget.name === "caption_preview");
            if (!preview) {
                // Older workflows created one widget per caption. One scrolling
                // widget keeps long batches within the node when it is resized.
                for (const widget of [...(node.widgets ?? [])]) {
                    if (widget.name?.startsWith("item_")) {
                        widget.onRemove?.();
                        node.widgets.splice(node.widgets.indexOf(widget), 1);
                    }
                }
                preview = ComfyWidgets.STRING(
                    node, "caption_preview", ["STRING", { multiline: true }], app,
                ).widget;
                preview.serialize = false;
                preview.options ??= {};
                preview.options.serialize = false;
                if (preview.inputEl) {
                    preview.inputEl.readOnly = true;
                    preview.inputEl.style.overflow = "auto";
                    preview.inputEl.style.resize = "none";
                    preview.inputEl.style.minHeight = "0";
                    preview.inputEl.style.whiteSpace = "pre-wrap";
                    preview.inputEl.style.overflowWrap = "anywhere";
                }
            }
            preview.value = texts.length > 1
                ? texts.map((text, index) => `[${index}]\n${text}`).join("\n\n")
                : texts[0] ?? "";
            node.setDirtyCanvas(true, true);
        }

        const onNodeCreated = nodeType.prototype.onNodeCreated;
        nodeType.prototype.onNodeCreated = function () {
            const result = onNodeCreated?.apply(this, arguments);
            display(this, this.properties?.stored_text ?? []);
            this.setSize([Math.max(this.size[0], 280), Math.max(this.size[1], 180)]);
            return result;
        };

        const onExecuted = nodeType.prototype.onExecuted;
        nodeType.prototype.onExecuted = function (message) {
            onExecuted?.apply(this, arguments);
            if (message?.text) display(this, message.text);
        };

        const onConfigure = nodeType.prototype.onConfigure;
        nodeType.prototype.onConfigure = function () {
            const result = onConfigure?.apply(this, arguments);
            display(this, this.properties?.stored_text ?? []);
            return result;
        };
    },
});
