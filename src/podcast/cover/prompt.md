Create a full-bleed, textless 1:1 editorial illustration depicting the lead story below.

## Lead Story

- Headline: {{ lead_title }}
- Episode title: {{ title }}
- Summary: {{ summary }}
{% if lead_facts %}- Key facts:
{% for fact in lead_facts %}  - {{ fact }}
{% endfor %}{% endif %}

## Visual Direction

- **Full-bleed dark canvas:** Fill the entire 1:1 square edge-to-edge with a continuous `#0D1117` matte dark charcoal background with subtle screenprint grain.
- **Editorial conceptual art:** Illustrate one bold, witty conceptual metaphor for the lead story in the spirit of *The Economist* or *New Yorker* minimalist print illustration, built from sculptural, expressive geometric forms.
- **Reference palette only:** Inherit only the reference cover's `#0D1117` charcoal texture, emerald green, coral-red, and off-white palette on a purely visual, textless canvas.
- **Thumbnail clarity:** Float one compact silhouette built from a few bold forms inside the center 60% safe zone, framed by generous `#0D1117` margin on all four sides so it reads cleanly at 50x50px.
