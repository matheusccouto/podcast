Create a full-bleed, textless 1:1 editorial illustration (1400x1400) depicting the lead story below.

## Lead Story

- Headline: {{ lead_title }}
- Episode title: {{ title }}
- Summary: {{ summary }}
{% if lead_facts %}- Key facts:
{% for fact in lead_facts %}  - {{ fact }}
{% endfor %}{% endif %}

## Visual Direction

- **Full-bleed dark canvas:** Fill the entire 1:1 square edge-to-edge with a continuous `#0D1117` matte dark charcoal background with subtle screenprint grain.
- **Editorial conceptual art:** Illustrate one bold, witty conceptual metaphor for the lead story in the spirit of *The Economist* or *New Yorker* minimalist print illustration — use sculptural, expressive shapes rather than literal UI mockups, diagram arrows, or stock tech icons.
- **Reference palette only:** Inherit only the reference cover's `#0D1117` charcoal texture, emerald green, coral-red, and off-white palette on a purely visual, textless canvas.
- **Thumbnail clarity:** Keep the entire illustration as one self-contained floating silhouette built from a few bold, uncluttered shapes centered inside the middle 60% of the canvas, completely surrounded by empty `#0D1117` margin on all four sides, so it reads cleanly at 50x50px.
