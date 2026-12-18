from typing import Dict, Any

DISEASE_KNOWLEDGE_BASE: Dict[str, Dict[str, Any]] = {
    "ALGAL SPOT": {
        "display_name": "Algal Leaf Spot (Red Rust)",
        "scientific_name": "Cephaleuros virescens Kunze",
        "is_healthy": False,
        "symptoms": [
            "Circular to irregular velvety, orange-red to rust-brown spots on the upper leaf surface.",
            "Spots may coalesce into larger crusty patches as the algal thallus matures.",
            "Older lesions can turn greenish-gray and leave necrotic tissue underneath.",
        ],
        "causes": "Caused by the parasitic green alga Cephaleuros virescens, favored by high humidity, poor canopy ventilation, prolonged leaf wetness, and nutrient-stressed rubber trees.",
        "treatment": [
            "Prune overly dense lower branches to improve air circulation and sunlight penetration.",
            "Remove and destroy heavily infected fallen leaves to reduce inoculum pressure.",
            "Consult local rubber research extension services or licensed agronomists before applying any registered copper-based algicide/fungicide according to official label instructions.",
        ],
        "prevention": [
            "Maintain recommended planting spacing and regular canopy pruning.",
            "Ensure balanced soil fertilization (especially potassium and nitrogen) to keep trees vigorous.",
            "Improve plantation drainage to lower ambient microclimate humidity.",
        ],
        "references": [
            "CABI Compendium: Cephaleuros virescens (algal leaf spot of rubber)",
            "International Rubber Research and Development Board (IRRDB) - Rubber Leaf Disease Management Guidelines",
            "Nelson, S.C. (2008). Cephaleuros Species, the Plant-Parasitic Green Algae. University of Hawaii CTAHR.",
        ],
    },
    "LEAF SPOT": {
        "display_name": "Rubber Leaf Spot (Corynespora / Colletotrichum / Bird's Eye)",
        "scientific_name": "Corynespora cassiicola / Colletotrichum gloeosporioides / Bipolaris heveae",
        "is_healthy": False,
        "symptoms": [
            "Circular to irregular brown or dark-necrotic spots, often surrounded by a chlorotic yellow halo.",
            "Severe infections can exhibit railway-track necrosis along leaf veins (Corynespora) or papery shot-hole centers.",
            "Premature defoliation leading to canopy thinning and reduced latex yield.",
        ],
        "causes": "Fungal foliar pathogens (commonly Corynespora cassiicola or Colletotrichum spp.) spread via wind-borne conidia and rain splash during warm, humid periods.",
        "treatment": [
            "Isolate and monitor affected blocks; collect and compost/dispose of severely infected abscised leaves away from nursery stock.",
            "For nursery and young trees, seek agronomic guidance for targeted use of registered protectant or systemic fungicides compliant with local agricultural regulations.",
            "Support tree recovery with balanced foliar and soil nutrition.",
        ],
        "prevention": [
            "Plant tolerant/resistant Hevea brasiliensis clones recommended by national rubber research institutes.",
            "Avoid overhead irrigation late in the day to minimize prolonged leaf wetness.",
            "Conduct routine canopy scouting at the onset of the rainy season.",
        ],
        "references": [
            "Rubber Research Institute of Malaysia (RRIM) / Malaysian Rubber Board - Corynespora Leaf Fall & Leaf Spot Advisory",
            "CABI Crop Protection Compendium: Corynespora cassiicola on Hevea brasiliensis",
            "FAO Plant Production and Protection Guidelines for Natural Rubber",
        ],
    },
    "POWDERY MILDEW": {
        "display_name": "Powdery Mildew (Oidium Leaf Fall)",
        "scientific_name": "Oidium heveae Steinm.",
        "is_healthy": False,
        "symptoms": [
            "White to grayish-white powdery mycelial growth on young, tender expanding leaves.",
            "Infected leaflets become distorted, curled, or crinkled with yellowish-green blotches.",
            "Heavy early-stage infection causes young leaves to shrivel and drop (secondary leaf fall).",
        ],
        "causes": "Obligate biotrophic fungus Oidium heveae attacking young refoliating shoots during cool nights, morning mist/dew, and dry-to-humid transition weather.",
        "treatment": [
            "Monitor refoliation (wintering recovery) closely when young copper-brown and apple-green leaves emerge.",
            "Apply recommended sulfur-based or authorized anti-mildew treatments only under guidance from certified plantation extension officers and per official product labels.",
            "Avoid excessive nitrogen fertilization that triggers prolonged, vulnerable flush growth.",
        ],
        "prevention": [
            "Select clones with rapid, uniform wintering and refoliation to escape peak spore load.",
            "Establish early-warning weather monitoring during the refoliation window.",
            "Maintain proper plantation sanitation and weed control.",
        ],
        "references": [
            "IRRDB / Rubber Research Institute - Oidium heveae Secondary Leaf Fall Control",
            "CABI Compendium: Oidium heveae (powdery mildew of rubber)",
            "Lim, T.M. (1972). Epidemiology and control of Oidium secondary leaf fall of Hevea.",
        ],
    },
    "ANTHRACNOSE": {
        "display_name": "Colletotrichum Leaf Disease (Anthracnose)",
        "scientific_name": "Colletotrichum gloeosporioides / Colletotrichum acutatum",
        "is_healthy": False,
        "symptoms": [
            "Dark brown to black sunken lesions starting at leaf tips or margins, often with concentric rings.",
            "Young leaves show tip dieback, crinkling, and premature abscission.",
        ],
        "causes": "Fungal infection by Colletotrichum spp., favored by heavy rainfall, high humidity, and tender flush leaves.",
        "treatment": [
            "Prune dead twigs and remove infected leaf litter that harbor overwintering acervuli.",
            "Consult local agricultural extension specialists for approved fungicide rotation programs.",
        ],
        "prevention": [
            "Use disease-free budwood and nursery planting material.",
            "Improve air movement in dense nurseries and immature plantings.",
        ],
        "references": [
            "CABI Compendium: Colletotrichum gloeosporioides on Hevea brasiliensis",
            "Rubber Research Institute of India (RRII) - Abnormal & Colletotrichum Leaf Fall Management",
        ],
    },
    "NO DISEASE": {
        "display_name": "Healthy Rubber Leaf",
        "scientific_name": "Hevea brasiliensis (Healthy Foliage)",
        "is_healthy": True,
        "symptoms": [
            "Uniform vibrant green lamina without necrotic spots, chlorotic halos, or powdery fungal growth.",
            "Intact leaf margins and normal turgor.",
        ],
        "causes": "No pathogenic symptoms detected on the analyzed leaf surface.",
        "treatment": [
            "No chemical or curative intervention required.",
            "Continue routine plantation monitoring and balanced fertilization schedule.",
        ],
        "prevention": [
            "Maintain periodic scouting across plantation blocks.",
            "Keep drainage channels clear and follow recommended tapping & nutrition practices.",
        ],
        "references": [
            "IRRDB Good Agricultural Practices for Hevea brasiliensis",
        ],
    },
}


def get_treatment_info(disease_name: str) -> Dict[str, Any]:
    key = disease_name.strip().upper().replace("_", " ")
    if key in DISEASE_KNOWLEDGE_BASE:
        return DISEASE_KNOWLEDGE_BASE[key]
    for k, v in DISEASE_KNOWLEDGE_BASE.items():
        if k in key or key in k:
            return v
    if "HEALTHY" in key or "NO DISEASE" in key:
        return DISEASE_KNOWLEDGE_BASE["NO DISEASE"]
    if "CORYNESPORA" in key or "SPOT" in key or "PESTALOTIOPSIS" in key:
        return DISEASE_KNOWLEDGE_BASE["LEAF SPOT"]
    if "OIDIUM" in key or "MILDEW" in key:
        return DISEASE_KNOWLEDGE_BASE["POWDERY MILDEW"]
    if "COLLETOTRICHUM" in key or "ANTHRACNOSE" in key:
        return DISEASE_KNOWLEDGE_BASE["ANTHRACNOSE"]
    return {
        "display_name": disease_name,
        "scientific_name": "Hevea brasiliensis",
        "is_healthy": False,
        "symptoms": ["Visual anomalies detected on leaf surface. Requires specialist confirmation."],
        "causes": "Pathogen requires laboratory or field agronomist verification.",
        "treatment": [
            "Flag affected tree/block for field inspection by a plant pathologist.",
            "Avoid unverified chemical application until pathogen is confirmed.",
        ],
        "prevention": ["Maintain plantation hygiene and regular scouting."],
        "references": ["IRRDB Rubber Disease Diagnostic Manual"],
    }
