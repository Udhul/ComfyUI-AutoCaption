import { app } from "/scripts/app.js";
import { ComfyWidgets } from "/scripts/widgets.js";

app.registerExtension({
    name: "AutoCaption.ShowText",
    async beforeRegisterNodeDef(nodeType, nodeData, app) {
        if (nodeData.name === "AutoCaptionShowText") {

            // Main function to render widgets and adjust size
            const populate = (node, textList) => {
                // 1. Cleanup existing "item_" widgets
                if (node.widgets) {
                    for (let i = node.widgets.length - 1; i >= 0; i--) {
                        const w = node.widgets[i];
                        if (w.name && w.name.startsWith("item_")) {
                            w.onRemove?.(); // Clean up DOM listeners if any
                            node.widgets.splice(i, 1);
                        }
                    }
                }

                // 2. Create new widgets
                // We use a predefined height per box or let the widget calculate. 
                // For simplicity and stability, we use a fixed multiline height or scaling based on text length.
                const WIDGET_HEIGHT = 50; 
                
                textList.forEach((text, i) => {
                    // Create the standard string widget
                    const w = ComfyWidgets["STRING"](node, `item_${i}`, ["STRING", { multiline: true }], app).widget;
                    w.inputEl.readOnly = true;
                    w.inputEl.style.opacity = 0.8;
                    w.value = text;
                    w.inputEl.title = `Index: ${i}`;
                });

                // 3. Calculate Required Height
                // Header (approx 30px) + (Widgets * Height) + Padding
                const widgetCount = textList.length;
                // Get the grid size (usually 10 or 20 in Comfy). We default to 20 for safety.
                const slotHeight = LiteGraph.NODE_SLOT_HEIGHT || 20; 
                
                // Calculate space needed for widgets
                // Note: Standard Comfy widgets are usually placed automatically by computeSize, 
                // but we want to force the container to be big enough.
                const itemsHeight = widgetCount * (WIDGET_HEIGHT + 10); // +10 for margin
                const minHeaderHeight = 40;
                const padding = 20;
                
                const requiredHeight = minHeaderHeight + itemsHeight + padding;
                
                // 4. Resize Logic (Expand Only)
                const currentWidth = node.size[0];
                const currentHeight = node.size[1];

                // If the required height is greater than current, expand.
                // If required is smaller, KEEP current (respect user resize).
                if (requiredHeight > currentHeight) {
                    node.setSize([currentWidth, requiredHeight]);
                }
                
                // Force redraw
                node.setDirtyCanvas(true, true);
            };

            // --- Event: Node Created (Initialize Property) ---
            const onNodeCreated = nodeType.prototype.onNodeCreated;
            nodeType.prototype.onNodeCreated = function () {
                const r = onNodeCreated ? onNodeCreated.apply(this, arguments) : undefined;
                
                // Create a property to persist the text list in the workflow JSON
                if (!this.properties) this.properties = {};
                this.properties["stored_text"] = this.properties["stored_text"] || [];
                
                return r;
            };

            // --- Event: Python Execution Finished ---
            const onExecuted = nodeType.prototype.onExecuted;
            nodeType.prototype.onExecuted = function (message) {
                onExecuted?.apply(this, arguments);

                if (message && message.text) {
                    // Update property
                    this.properties["stored_text"] = message.text;
                    // Render
                    populate(this, message.text);
                }
            };

            // --- Event: Node Configured (Loaded from Workflow/Refresh) ---
            const onConfigure = nodeType.prototype.onConfigure;
            nodeType.prototype.onConfigure = function () {
                onConfigure?.apply(this, arguments);

                // Check for saved text
                const savedText = this.properties["stored_text"];
                
                if (savedText && Array.isArray(savedText) && savedText.length > 0) {
                    // CRITICAL: We wait one frame. 
                    // On load, the node.size might be reading from JSON. 
                    // If we resize immediately, it might conflict with the graph loader.
                    requestAnimationFrame(() => {
                        populate(this, savedText);
                    });
                }
            };
        }
    },
});
