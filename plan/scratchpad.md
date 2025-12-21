Keep everything as it is now, unless a specific change is required. 
Do not alter formatting or commentary. should be kept in english. 

Just make the requested changes work.

Show the updated code, with everything being the same, unless a change was needed.



issue:
the show text node now allows expanding below the size of the contained text in the textbox. this is fine, but now the containing text sometimes just clip over the not and come out of bounds as the node is baing manually resized smaller. The wanted behavior is that the textbox and content stays within the node, and scrollbar appears (this sometimes happens, but not always. sometimes, the node glitches and that bad cropping out of bounds happens)


- UAT:
Currently, the main unet, clip etc may be loaded on the device, for example gpu vram. When lmstudio tries to load the VL model too, there's no space on the vram. So if same device is selected, the node must temporarily offload necessary memory to RAM, so the lmstudio VL model can be loaded. after unload, the offloaded memory can be placed back in the vram (for example). Lm studio also has an arg whether to keep model in memory. investigate that (meaning vram or ram?) and assess if we need to handle that in the node too. 


- Ideas/ TODO:

Make image input to vl caption optional (we can still intneract witl vl without image. only message)
Add model loader node. one for vl only (filter as we do currentyl) and one for all, both normal lm and vl. not embedding models.
Clearly list in the selector the model type vision or non vision.
Add ability for inference node (caption node) to work without vl model, when no image is given as input, or when image is given, but normal lm is given (warn that image is not included)
Loader mode forwards model type to inference node.
Loader node controls model config params seed and keep model in memory, and other params we may add in the future based on the config dict. (forward the relevant params to inference node). 
And direct unload  behavior via model.unload() is still controlled via the infenrece node, so set whether the model should be unloaded when that node is done. 
  -> In some cases, we may want to keep model in vram after the inference node is done, because it will be forwarded to a second stage inference node, or because we have enough vram.
Later, we will add a node to directly call model.unload() when that node is triggered. 
If two instances of a model laoder node are in the workflow and have selected the same model, they should reuse that resource, and follow the unload rules set in the workflow. If they target same model with different params, we may need to reload the model. If they target different models, may way try loading both at theyr points in the workflow. If fails due to limited vram, offload / unload unused, and load on demand. 
If the same model loader node feeds into two inference nodes, reuse the model, and follow direct unload rules set through the inference node.

device selector/handler for compute to this node. 

Node progression bar for multiple images input

batch text (batch multiple text inputs together to one list)

these are planned features. Make implementation plan, so we can implement them gradually, building towards the new state. Such that each implementation step is not counterintuitive to the desired end state. But also such that each implementation step is limited in scope, so we can tackle any issues that may arise along the way. Plan the lineage of these implementation steps, with a short description for each, with requirements, and compatibility with current and future scope. And important things to ensure in the implementation. Output plan as plain text.





https://lmstudio.ai/docs/python/manage-models/list-downloaded
https://lmstudio.ai/docs/python/manage-models/list-loaded
https://lmstudio.ai/docs/python/manage-models/loading
Use this pattern? When reusing a model that is kept in ram memory.

Generally, for closing interaction:
import lms

import lmstudio as lms

with lms.Client() as client:
    model = client.llm.model()






PROJEKTPLAN: [VALGT TITEL] - AUTOMATION & BATCH ENGINE

MÅLSÆTNING FOR END-STATE (OVERSIGT)
Systemet skal fungere som en central motor for workflow-automatisering i ComfyUI. Formålet er at muliggøre batch-processering af billeder og tekst, oprettelse af datasæt, og prompt-generering via (V)LLM-backends. Arkitekturen adskiller konfiguration, hukommelsesstyring, inferens og utility-logik for at understøtte opgaver som "constructed thinking" og betinget forgrening uden at øge systemets kompleksitet unødvendigt.

Systemet skal transformeres fra en monolitisk struktur til et modulært økosystem, hvor model-konfiguration, hukommelsesstyring og inferens er adskilt. Dette muliggør chat-flows, genbrug af VRAM-ressourcer og multimodal fleksibilitet (med eller uden billeder).

MODULÆR INTERAKTIONS-MODEL
1. LOADER NODES: Etablerer forbindelsen (Backend Agnostisk Adapter). Håndterer VRAM/RAM adfærd og sender et standardiseret MODEL_PROXY objekt videre.
2. INFERENCE NODE: Modtager MODEL_PROXY samt valgfri billeder/beskeder. Understøtter multimodalitet og kontrollerer unload-adfærd.Her styres det, om modellen skal blive i VRAM efter brug (unload_after_execution).
3. LOGIC & BRANCHING: Muliggør betinget flow baseret på model-output (f.eks. structured JSON eller tjek af indhold). (Senere, avanceret. Skal ikke med i den foreløbige plan)
4. DATASET UTILITIES: Noder til load af billeder (med billede navn og evt captions, også som output slots) fra mappehåndtering af billednavne, eksisterende captions og lagring af augmenterede data.
5. TEXT UTILITIES: Manipulation af tekst (prefix, postfix, replace) og visning/selektion af batch-resultater.
6. UNLOAD NODE: En manuel unloader node til at rydde VRAM på et specifikt punkt i workflowet og blot sende inputtet videre.

FASE 1: TEKST-UTILITY & BATCH VISNING  (LAV KOMPLEKSITET) (FÆRDIG; UAT)
Trin 1.1: Text Prefix/Postfix Node
- Beskrivelse: Node med to multiline tekstfelter (prefix og postfix). Tager STRING (enkelt eller liste).
- Logik: Tilføjer prefix før og postfix efter hver streng. Returnerer STRING liste i samme format som input.
- Vigtigt: Skal understøtte INPUT_IS_LIST for at bevare batch-lineage og rækkefølge.

Trin 1.2: Text Replacer Node
- Beskrivelse: Node med to multiline tekstfelter (find og replace). Søg/erstat i tekst-batches. Understøtter multiline find/replace.
- Logik: Erstatter alle forekomster af mønsteret med den nye tekst i alle strenge i listen. Understøtter batch-input.'

Trin 1.3: ShowText & Index Selector (Select Index) ALLEREDE IMPLEMENTERET
- Beskrivelse: Visuel batch-oversigt med evnen til at vælge og videresende et specifikt indeks (med wrap-around/clamp logik).

Notes:
The text utility nodes (Text Prefix/Postfix, Text Replacer) should:
- Inherit from a common base class to avoid code duplication
- Include proper IS_CHANGED implementation for each parameter

FASE 2: MODULÆR ARKITEKTUR (LOADERS OG INFERENCE)
Trin 2.1: Model Loaders (VL Only & All Models)
- To noder: En filtreret til Vision (VL) og en "Universal" til alle (undtagen embedding models).
- Selector: Universal loader skal tydeligt liste modeltype [Vision] eller [Text] i dropdown. VL loader viser kun vision modeller (intet prefix nødvendigt her).
- Parametre: Port, seed, keepModelInMemory (System RAM flag). Avanceret version af noden: Flere parametre fra LLMLoadModelConfig.
- I noden kan backend vælges (LM Studio supported i begyndelsen. Flere senere. Senere supporterer vi generelt alle servere med OpenAI API protokol).
- Backend opsættes med hostname (default 127.0.0.1) og port (default 1234) (hver deres widget)
- Output: "MODEL_PROXY" objekt (indkapsler klient-instans, model_navn, konfig og type-flag).
- Ressource-logik: Hvis to loader-noder vælger samme model -> genbrug ressource. Hvis forskellige params -> reload model. Hvis forskellige modeller -> forsøg at indlæse begge; hvis VRAM mangler, offload/unload unused on demand.

Trin 2.2: Universal Inference Node (Opdateret Captioner (nyt navn skal findes, da denne node er inferens, som er til mere end captions))
- Beskrivelse: Modtager MODEL_PROXY objekt.
- Optional Image: Gør "image" input valgfrit (COMFY_TYPE: IMAGE).
- Logik-håndtering:
  - Ingen image + Non-Vision model: Kør normal tekst-chat.
  - Ingen image + VL model: Kør normal tekst-chat.
  - Image + Non-Vision model: Kør tekst-chat, men send advarsel til konsol om at billedet ignoreres.
  - Image + VL model: Kør fuld multimodal inference.
- Unload Adfærd: Introducer BOOLEAN "unload_after_execution". Hvis False, bliver modellen i VRAM til næste node/inference. Hvis True, kaldes model.unload() øjeblikkeligt efter output er genereret. ( Der er forskel på denne funktion til at unloade modellen, og parametren til model opsætning om keep model i memory)

Notes:
- Model Loaders:
  - Should cache model instances by (model_name + config_hash) rather than just model name
  - Need reference counting for shared instances
  - Consider adding a "device" parameter (CPU/GPU/VRAM ratio)
- Inference Node:
  - Add support for streaming responses
  - Implement proper error recovery paths
  - Should validate MODEL_PROXY object before execution

FASE 3: DATASET, AUTOMATION & BATCH FEEDBACK
Trin 3.1: Dataset Input/Output Nodes
- Beskrivelse: Noder til at indlæse filnavne sammen med billeder og mappe evt. eksisterende captions fra filer (vælg caption extension, captions med samme base navn som billedet, men caption-extension, .txt er default).
- Lagring: Node til at gemme augmenterede captions/billeder i strukturerede mapper i workflowet.

Trin 3.2: Progress Bar (pbar)
- Beskrivelse: Implementer ComfyUI progress bar (pbar) i Inference-noden til visuel feedback ved behandling af flere billeder i et batch.

Trin 3.3: Dynamisk Memory Management
- Beskrivelse: Logik der kun kalder model_management.unload_all_models() når det er strengt nødvendigt for at give plads til backenden. Håndterer delte model-instanser korrekt (f.eks. hvis én loader føder ind i to parallelle inference noder).

Notes:
- Dataset Nodes:
  - Alternative batch loader version: Batch loading (by max batch size, and batch index selector)
  - Dataset loader option when existing captions: Ignore / Include. When ignoring, those images will not be included in the batch.
  - Need recursive directory scanning option
  - Should handle caption file formats (JSON, CSV) in addition to TXT
  - Add validation for image-caption pairing


FASE 4: LOGIK OG MANUEL KONTROL
Trin 4.1: Conditional Branching Node
- Beskrivelse: Simpel logik-node der kan styre workflowets retning baseret på model-output (f.eks. hvis et specifikt keyword eller struktur findes i outputtet). Dette er en avanceret node, som ikke er en del af den foreløbige plan, men vi skal bygge på en måde så vi ikke blokerer muligheden for sådan en node.

Trin 4.2: Manual Unload Node
- Beskrivelse: Modtager MODEL_PROXY objekt OG tekst (enkelt eller list). Når både MODEL_PROXY og teksten når til denne node bliver den aktiveret. Ved aktivering kaldes model.unload() direkte for at tømme VRAM manuelt på et strategisk punkt i workflowet. 

VIGTIGE IMPLEMENTERINGSREGLER:
- HOLD DET SIMPELT: Byg kun planlagte features. Undgå at øge kompleksiteten udover det forespurgte.
- SINGLETON MØNSTER: Bevar den globale klient-instans for at undgå at spawne uendelige websocket-tråde (Thread-X).
- ATEXIT CLEANUP: Sørg for at alle klientsessioner lukkes pænt ved ComfyUI shutdown for at undgå terminal-støj.
- UI PERSISTENCE: JavaScript-delen af tekst-noder skal huske "cached_text" og kun resize hvis det er nødvendigt for at udvide (expand-only logik). Allerede implementeret for Show text node. We don't use js node extension unless strictly required.
- IS_CHANGED: Skal implementeres på alle noder for at undgå unødvendig re-execution. Hash skal inkludere både tekst-indhold og kontrol-parametre (som seed).
- ERROR HANDLING: Systemet skal aldrig crashe ved manglende image-input; det skal blot degradere gracefully til tekst-only tilstand.
- FLEKSIBILITET: Mange noder skal kunne håndtere forskellige indput formater, såsom Billede/liste af billeder, tekst/liste med tekster fj. comfyui's måde at bære disse typer, og vores eksisterende implementering af dynamisk input dimension. 

Current Implementation Issues:
- The LMStudioCaptioner directly calls unload_all_models() which is aggressive
- No reference counting for shared model instances
- Error handling could be more granular








