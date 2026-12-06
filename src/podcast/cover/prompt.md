Create a full-bleed, textless 1:1 editorial illustration (1400x1400) depicting ONLY the lead story below.

## Lead Story

- Lead story: {{ lead_title }}
- Episode title: {{ title }}
- Context: {{ summary }}
{% if lead_facts %}- Key facts:
{% for fact in lead_facts %}  - {{ fact }}
{% endfor %}{% endif %}

## Visual Direction

- **Full-bleed dark canvas:** Fill the entire 1:1 square edge-to-edge with a continuous `#0D1117` matte dark charcoal background extending all the way to every outer edge, completely free of borders, frames, mats, or outer whitespace.
- **Lead story only:** Illustrate one clear, unmistakable conceptual object or scene grounded directly in the lead story using clean, minimalist geometric editorial art—ignoring any secondary topics mentioned in the context.
- **Palette from reference only:** Inherit only the reference cover's dark `#0D1117` charcoal texture, emerald green, coral-red, and crisp off-white palette while keeping the artwork purely visual and completely free of words, letters, numbers, logos, or typography.
- **Thumbnail legibility:** Center one bold, high-contrast silhouette surrounded by open `#0D1117` background so it reads instantly at 50x50px.
