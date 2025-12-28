import { app } from "/scripts/app.js";
import { ComfyWidgets } from "/scripts/widgets.js";

app.registerExtension({
    name: "AutoCaption.ShowText",
    async beforeRegisterNodeDef(nodeType, nodeData, app) {
        if (nodeData.name === "AutoCaptionShowText") {
            
            const clearTextWidgets = function(node) {
                if (!node.widgets) {
                    return;
                }
                if (node.id != null) {
                    document
                        .querySelectorAll(`[data-autocaption-node="${node.id}"]`)
                        .forEach((el) => el.remove());
                }
                const originalWidgets = [...node.widgets];
                for (const w of originalWidgets) {
                    if (w?.name && w.name.startsWith("item_")) {
                        w.inputEl?.remove();
                    }
                }
                node.widgets = originalWidgets.filter(w => !(w?.name && w.name.startsWith("item_")));
                if (node.widgets_values) {
                    node.widgets_values = node.widgets_values.filter((_, idx) => {
                        const widget = originalWidgets[idx];
                        return !(widget?.name && widget.name.startsWith("item_"));
                    });
                    if (node.widgets_values.length !== node.widgets.length) {
                        node.widgets_values = node.widgets.map((widget) => widget?.value);
                    }
                }
            };

            // Helper function to render boxes without changing your logic
            const applyTextWidgets = function(node, rawData) {
                const items = Array.isArray(rawData) ? rawData : [];
                clearTextWidgets(node);

                // 2. Create a separate box for each item
                items.forEach((item, i) => {
                    const widgetName = `item_${i}`;
                    
                    // Create the multiline widget
                    const w = ComfyWidgets["STRING"](
                        node, 
                        widgetName, 
                        ["STRING", { multiline: true }], 
                        app
                    ).widget;
                    
                    w.inputEl.readOnly = true;
                    w.value = item;
                    w.serialize = false;
                    w.inputEl.dataset.autocaptionNode = node.id;
                    
                    // --- HOVER HINT ---
                    // This shows a native tooltip when hovering over the box
                    w.inputEl.title = `Source Index: ${i} | Total items: ${items.length}`;
                    
                    // --- STYLING ---
                    w.inputEl.style.borderLeft = "4px solid #94c5ff";
                    w.inputEl.style.marginBottom = "8px";
                    w.inputEl.style.fontSize = "11px";
                    w.inputEl.style.fontFamily = "monospace";
                    
                    // Add a subtle placeholder if empty
                    if (!item || item.trim() === "") {
                        w.value = `(Index ${i} is empty)`;
                        w.inputEl.style.opacity = "0.5";
                    }
                });

                // 3. Size calculation - FIXED to prioritize manual/cached size and only expand height
                const minWidth = 100;
                const widgetHeight = 40;
                const requiredHeight = Math.max(100, items.length * (widgetHeight + 12) + 40);
                
                // Retrieve last known manual/stored size from properties to prevent shrinking
                let targetWidth = node.properties["persistent_width"] || (node.size ? node.size[0] : minWidth);
                let targetHeight = node.properties["persistent_height"] || (node.size ? node.size[1] : 100);

                // Logic: Only increase height if required. Only ensure minWidth.
                const finalWidth = Math.max(targetWidth, minWidth);
                const finalHeight = Math.max(targetHeight, requiredHeight);
                
                node.setSize([finalWidth, finalHeight]);
                node.setDirtyCanvas(true, true);
            };

            // Store manual resize dimensions in properties so they survive refreshes and updates
            const onResize = nodeType.prototype.onResize;
            nodeType.prototype.onResize = function (size) {
                if (size) {
                    this.properties["persistent_width"] = size[0];
                    this.properties["persistent_height"] = size[1];
                }
                const result = onResize?.apply(this, arguments);
                if (this.properties) {
                    const cached = Array.isArray(this.properties["cached_text"])
                        ? this.properties["cached_text"]
                        : [];
                    applyTextWidgets(this, cached);
                }
                return result;
            };

            // Ensure initialization of properties
            const onNodeCreated = nodeType.prototype.onNodeCreated;
            nodeType.prototype.onNodeCreated = function () {
                const r = onNodeCreated ? onNodeCreated.apply(this, arguments) : undefined;
                if (!this.properties) {
                    this.properties = {};
                }
                    this.properties["cached_text"] = this.properties["cached_text"] || [];
                return r;
            };

            const onExecuted = nodeType.prototype.onExecuted;
            nodeType.prototype.onExecuted = function (message) {
                onExecuted?.apply(this, arguments);
                
                if (message?.text !== undefined) {
                    const newItems = Array.isArray(message.text) ? message.text : [];
                    // Check if the new text is identical to what we already have
                    const newTextJSON = JSON.stringify(newItems);
                    const oldTextJSON = JSON.stringify(this.properties["cached_text"]);
                    
                    if (newTextJSON === oldTextJSON) {
                        // If text is the same, do nothing (stops resizing/flickering)
                        return;
                    }

                    // Save for persistence
                    this.properties["cached_text"] = newItems;
                    applyTextWidgets(this, newItems);
                } else if (this.properties?.["cached_text"]?.length) {
                    this.properties["cached_text"] = [];
                    applyTextWidgets(this, []);
                }
            };

            // Restore state on refresh
            const onConfigure = nodeType.prototype.onConfigure;
            nodeType.prototype.onConfigure = function () {
                onConfigure?.apply(this, arguments);
                if (this.properties?.["cached_text"]) {
                    // Timeout ensures the node is fully initialized before rendering
                    setTimeout(() => {
                        // Pass a flag or logic check if we strictly shouldn't resize here, 
                        // but applyTextWidgets now handles this via persistent properties.
                        applyTextWidgets(this, this.properties["cached_text"]);
                    }, 0);
                } else {
                    clearTextWidgets(this);
                }
            };
        }
    },
});
