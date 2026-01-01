import { app } from "/scripts/app.js";

const AUX_ID = "Udhul/ComfyUI-AutoCaption";
const AUX_ID_PATTERN = /^[^/]+\/[^/]+$/;

const ensureAuxId = (properties) => {
    if (!properties) {
        return;
    }
    const current = properties.aux_id;
    if (typeof current !== "string" || !AUX_ID_PATTERN.test(current)) {
        properties.aux_id = AUX_ID;
    }
};

app.registerExtension({
    name: "AutoCaption.NodeMetadata",
    async beforeRegisterNodeDef(nodeType, nodeData) {
        if (!nodeData?.name?.startsWith("AutoCaption")) {
            return;
        }

        const onNodeCreated = nodeType.prototype.onNodeCreated;
        nodeType.prototype.onNodeCreated = function () {
            const result = onNodeCreated ? onNodeCreated.apply(this, arguments) : undefined;
            this.properties = this.properties || {};
            ensureAuxId(this.properties);
            return result;
        };

        const onConfigure = nodeType.prototype.onConfigure;
        nodeType.prototype.onConfigure = function () {
            const result = onConfigure ? onConfigure.apply(this, arguments) : undefined;
            this.properties = this.properties || {};
            ensureAuxId(this.properties);
            return result;
        };
    },
});
