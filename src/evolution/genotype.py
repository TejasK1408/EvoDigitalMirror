"""Continuous genotype encoding for the evolutionary fashion system."""

# Each feature has a fixed, ordered set of possible categories.
# Every list runs from one extreme to the other, so that the arithmetic in
# differential evolution moves between similar categories.
_COLORS_BY_HUE = [
    # neutrals, light to dark
    "#FFFFFF", "#F5F5DC", "#D3D3D3", "#C0C0C0", "#808080", "#000000",
    # reds to pinks, around the colour wheel
    "#8B0000", "#800000", "#A52A2A", "#B22222", "#FF0000", "#FF6347", "#FF4500",
    "#FFA500", "#DAA520", "#FFD700", "#FFFF00", "#7FFF00", "#00FF00", "#008000",
    "#2E8B57", "#008080", "#00FFFF", "#00CED1", "#0000FF", "#4B0082", "#800080",
    "#FF00FF", "#FF1493", "#FFC0CB",
]

WOMEN_SCHEMA = {
    "color": _COLORS_BY_HUE,
    # less to more coverage
    "sleeve_length": ["sleeveless", "cap_sleeve", "short_sleeve", "elbow_length",
                      "three_quarter", "long_sleeve"],
    # closed/high to open/low
    "neckline": ["turtleneck_mock", "hooded", "crew_round", "collared_shirt", "boat_neck",
                 "square_neck", "scoop_neck", "v_neck", "sweetheart", "halter", "off_shoulder"],
    # short to long
    "length": ["cropped", "waist_length", "hip_length", "mini_short", "knee_length",
               "midi", "maxi_full_length"],
    # fitted to loose
    "silhouette": ["bodycon_tight", "slim_tailored", "wrap", "empire_waist", "regular_straight",
                   "a_line", "fit_and_flare", "boxy", "relaxed_oversized"],
    # plain to busy
    "pattern": ["solid_plain", "color_block", "striped", "plaid_checkered", "polka_dot",
                "geometric_abstract", "graphic_logo", "floral", "animal_print", "tie_dye"],
}

MEN_SCHEMA = {
    "color": _COLORS_BY_HUE,
    "sleeve_length": ["sleeveless", "short_sleeve", "three_quarter", "long_sleeve"],
    "neckline": ["turtleneck_mock", "mandarin_collar", "zip_collar", "hooded", "collared_shirt",
                 "polo_collar", "crew_round", "henley_placket", "v_neck"],
    "length": ["cropped", "waist_length", "hip_length", "mid_thigh_length", "knee_length_coat"],
    "silhouette": ["slim_fit", "tailored_blazer", "regular_fit", "boxy", "relaxed_oversized"],
    "pattern": ["solid_plain", "color_block", "striped", "plaid_checkered",
                "geometric_abstract", "graphic_logo", "tie_dye"],
}

FEATURE_SCHEMAS = {"women": WOMEN_SCHEMA, "men": MEN_SCHEMA}
FEATURE_SCHEMA = WOMEN_SCHEMA        # old name, still imported by other files


def generate_category_values(number_of_options):
    """Return equally spaced values strictly between 0 and 1."""
    if number_of_options < 1:
        raise ValueError("A feature must have at least one category.")
    return [(k + 1) / (number_of_options + 1) for k in range(number_of_options)]


CATEGORY_MAPPINGS = {
    g: {f: dict(zip(cats, generate_category_values(len(cats)))) for f, cats in schema.items()}
    for g, schema in FEATURE_SCHEMAS.items()
}
CATEGORY_MAPPING = CATEGORY_MAPPINGS["women"]


def generate_category_values(number_of_options):
    """Return equally spaced values strictly between 0 and 1."""
    if number_of_options < 1:
        raise ValueError("A feature must have at least one category.")

    return [
        (k + 1) / (number_of_options + 1)
        for k in range(number_of_options)
    ]


# Gender-aware mappings: gender -> feature -> category -> gene value
CATEGORY_MAPPINGS = {
    gender: {
        feature: dict(
            zip(
                categories,
                generate_category_values(len(categories))
            )
        )
        for feature, categories in schema.items()
    }
    for gender, schema in FEATURE_SCHEMAS.items()
}

# Backward compatibility for older modules.
# New code should use CATEGORY_MAPPINGS[gender].
CATEGORY_MAPPING = CATEGORY_MAPPINGS["women"]



# IMPORTANT:
# These six attribute records are DEMONSTRATION VALUES so that the integration
# can run immediately. Replace each record with the characteristics visible
# in the corresponding shopping_assets/dressN.jfif image.
# Do not change the feature names unless you also update FEATURE_SCHEMA.
DRESS_ATTRIBUTES = {
    "ITEMS": {
        1: {"color": "#000000", "sleeve_length": "short_sleeve", "neckline": "crew_round", "length": "midi", "silhouette": "a_line", "pattern": "solid_plain"},
        2: {"color": "#FFFFFF", "sleeve_length": "sleeveless", "neckline": "v_neck", "length": "maxi_full_length", "silhouette": "regular_straight", "pattern": "floral"},
        3: {"color": "#FF0000", "sleeve_length": "long_sleeve", "neckline": "square_neck", "length": "knee_length", "silhouette": "fit_and_flare", "pattern": "graphic_logo"},
        4: {"color": "#0000FF", "sleeve_length": "three_quarter", "neckline": "collared_shirt", "length": "mini_short", "silhouette": "bodycon_tight", "pattern": "striped"},
        5: {"color": "#008000", "sleeve_length": "short_sleeve", "neckline": "sweetheart", "length": "midi", "silhouette": "empire_waist", "pattern": "geometric_abstract"},
        6: {"color": "#FFFF00", "sleeve_length": "sleeveless", "neckline": "crew_round", "length": "maxi_full_length", "silhouette": "a_line", "pattern": "floral"},
        7: {"color": "#FFA500", "sleeve_length": "long_sleeve", "neckline": "square_neck", "length": "knee_length", "silhouette": "fit_and_flare", "pattern": "graphic_logo"},
        8: {"color": "#800080", "sleeve_length": "short_sleeve", "neckline": "sweetheart", "length": "midi", "silhouette": "empire_waist", "pattern": "geometric_abstract"},
        9: {"color": "#00FFFF", "sleeve_length": "sleeveless", "neckline": "halter", "length": "maxi_full_length", "silhouette": "wrap", "pattern": "tie_dye"},
        10: {"color": "#FF00FF", "sleeve_length": "long_sleeve", "neckline": "off_shoulder", "length": "knee_length", "silhouette": "fit_and_flare", "pattern": "floral"},
        11: {"color": "#808080", "sleeve_length": "three_quarter", "neckline": "collared_shirt", "length": "mini_short", "silhouette": "bodycon_tight", "pattern": "striped"},
        12: {"color": "#A52A2A", "sleeve_length": "short_sleeve", "neckline": "v_neck", "length": "midi", "silhouette": "regular_straight", "pattern": "solid_plain"},
        13: {"color": "#800000", "sleeve_length": "sleeveless", "neckline": "crew_round", "length": "maxi_full_length", "silhouette": "a_line", "pattern": "floral"},
        14: {"color": "#008080", "sleeve_length": "long_sleeve", "neckline": "square_neck", "length": "knee_length", "silhouette": "fit_and_flare", "pattern": "graphic_logo"},
        15: {"color": "#FFD700", "sleeve_length": "short_sleeve", "neckline": "sweetheart", "length": "midi", "silhouette": "empire_waist", "pattern": "geometric_abstract"},
        16: {"color": "#C0C0C0", "sleeve_length": "sleeveless", "neckline": "halter", "length": "maxi_full_length", "silhouette": "wrap", "pattern": "tie_dye"},
        17: {"color": "#00FF00", "sleeve_length": "long_sleeve", "neckline": "off_shoulder", "length": "knee_length", "silhouette": "fit_and_flare", "pattern": "floral"},
        18: {"color": "#F5F5DC", "sleeve_length": "three_quarter", "neckline": "collared_shirt", "length": "mini_short", "silhouette": "bodycon_tight", "pattern": "striped"},
        19: {"color": "#D3D3D3", "sleeve_length": "short_sleeve", "neckline": "v_neck", "length": "midi", "silhouette": "regular_straight", "pattern": "solid_plain"},
        20: {"color": "#B22222", "sleeve_length": "sleeveless", "neckline": "crew_round", "length": "maxi_full_length", "silhouette": "a_line", "pattern": "floral"},
    }

}

ATTRIBUTE_DESCRIPTIONS = {
    "color": {
        "#FFFFFF": "white",
        "#000000": "black",
        "#FF0000": "red",
        "#008000": "green",
        "#0000FF": "blue",
        "#FFFF00": "yellow",
        "#FFA500": "orange",
        "#800080": "purple",
        "#00FFFF": "cyan",
        "#FFC0CB": "pink",
        "#808080": "gray",
        "#A52A2A": "brown",
        "#800000": "maroon",
        "#008080": "teal",
        "#FFD700": "gold",
        "#C0C0C0": "silver",
        "#00FF00": "lime green",
        "#FF00FF": "magenta",
        "#F5F5DC": "beige",
        "#D3D3D3": "light gray",
        "#B22222": "firebrick red",
        "#FF4500": "orange red",
        "#2E8B57": "sea green",
        "#DAA520": "goldenrod yellow",
        "#4B0082": "indigo",
        "#7FFF00": "chartreuse green",
        "#FF1493": "deep pink",
        "#00CED1": "dark turquoise",
        "#8B0000": "dark red",
        "#FF6347": "tomato red",
    },

    "sleeve_length": {
        "sleeveless": "sleeveless",
        "cap_sleeve": "cap sleeves",
        "short_sleeve": "short sleeves",
        "elbow_length": "elbow-length sleeves",
        "three_quarter": "three-quarter sleeves",
        "long_sleeve": "long sleeves",
        "asymmetric": "asymmetric single-shoulder sleeve",
        "not_applicable": "garment without sleeves or upper bodice",
    },

    "neckline": {
        "crew_round": "round crew neckline",
        "v_neck": "V-shaped neckline",
        "scoop_neck": "scoop neckline",
        "square_neck": "square neckline",
        "boat_neck": "wide boat neckline",
        "sweetheart": "sweetheart neckline",
        "turtleneck_mock": "high turtleneck or mock neckline",
        "collared_shirt": "collared shirt neckline",
        "off_shoulder": "off-the-shoulder neckline",
        "halter": "halter neckline",
        "hooded": "hooded neckline",
        "not_applicable": "garment without a neckline",
    },

    "length": {
        "cropped": "cropped length above the waist",
        "waist_length": "waist-length",
        "hip_length": "hip-length",
        "mini_short": "mini short length",
        "knee_length": "knee-length",
        "midi": "mid-calf midi length",
        "maxi_full_length": "full-length maxi",
        "high_low": "asymmetric high-low hemline",
    },

    "silhouette": {
        "bodycon_tight": "tight form-fitting bodycon silhouette",
        "slim_tailored": "slim tailored silhouette",
        "regular_straight": "regular straight silhouette",
        "relaxed_oversized": "relaxed oversized silhouette",
        "a_line": "flared A-line silhouette",
        "fit_and_flare": "fit and flare silhouette",
        "empire_waist": "high empire waist silhouette",
        "wrap": "wrap-style silhouette",
        "boxy": "loose boxy silhouette",
    },

    "pattern": {
        "solid_plain": "plain solid single-color design",
        "color_block": "color block pattern",
        "striped": "striped pattern",
        "plaid_checkered": "plaid or checkered pattern",
        "polka_dot": "polka dot pattern",
        "floral": "floral print pattern",
        "geometric_abstract": "geometric or abstract pattern",
        "animal_print": "animal print pattern",
        "graphic_logo": "graphic print or logo design",
        "tie_dye": "tie-dye pattern",
    },
}

_MEN_EXTRA = {
    "neckline": {
        "henley_placket": "henley neckline with a button placket",
        "polo_collar": "polo collar",
        "mandarin_collar": "mandarin band collar",
        "zip_collar": "zip-up collar",
    },
    "length": {
        "mid_thigh_length": "mid-thigh length",
        "knee_length_coat": "knee-length long coat",
    },
    "silhouette": {
        "slim_fit": "slim fit silhouette",
        "regular_fit": "regular fit silhouette",
        "tailored_blazer": "tailored structured silhouette",
    },
}
for _feature, _extra in _MEN_EXTRA.items():
    ATTRIBUTE_DESCRIPTIONS[_feature].update(_extra)


def encode_dress(dress, gender="women"):
    """Encode one attribute dictionary as a continuous genotype list."""
    schema = FEATURE_SCHEMAS[gender]
    missing = [feature for feature in schema if feature not in dress]
    if missing:
        raise ValueError(f"Missing features: {', '.join(missing)}")

    genotype = []
    for feature, categories in schema.items():
        category = dress[feature]
        if category not in CATEGORY_MAPPINGS[gender][feature]:
            raise ValueError(
                f"Unknown category {category!r} for {feature!r}. "
                f"Choose one of: {categories}"
            )
        genotype.append(CATEGORY_MAPPINGS[gender][feature][category])
    return genotype


def encode_population(dresses, gender="women"):
    return [encode_dress(dress, gender) for dress in dresses]


def decode_gene(feature, gene, gender="women"):
    """Snap one continuous gene to the nearest category of its feature."""
    categories = FEATURE_SCHEMAS[gender][feature]
    values = generate_category_values(len(categories))
    best = min(range(len(categories)), key=lambda i: abs(values[i] - gene))
    return categories[best]


def decode_genotype(genotype, gender="women"):
    """Convert a six-gene list back into a {feature: category} dict."""
    return {f: decode_gene(f, g, gender)
            for f, g in zip(FEATURE_SCHEMAS[gender], genotype)}


def display_genotype(dress_number, genotype, gender="women"):
    """Print a labelled genotype with the category each gene decodes to."""
    decoded = decode_genotype(genotype, gender)
    print(f"\nDress {dress_number} genotype:")
    for feature, gene in zip(FEATURE_SCHEMAS[gender], genotype):
        print(f"  {feature:14s}: {gene:.4f} -> {decoded[feature]}")