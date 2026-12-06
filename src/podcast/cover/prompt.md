Create a full-bleed, textless 1:1 editorial illustration (1400x1400) depicting the lead story below.

## Lead Story

- Headline: {{ lead_title }}
- Episode title: {{ title }}
- Summary: {{ summary }}
{% if lead_facts %}- Key facts:
{% for fact in lead_facts %}  - {{ fact }}
{% endfor %}{% endif %}

## Visual Direction

- **Full-bleed dark canvas:** Fill the entire 1:1 square edge-to-edge with a continuous `#0D1117` matte dark charcoal background.
- **Single iconic subject:** Illustrate one clear, minimalist geometric concept grounded directly in the lead story.
- **Reference palette only:** Inherit only the reference cover's `#0D1117` charcoal texture, emerald green, coral-red, and off-white palette on a purely visual, textless canvas.
- **Thumbnail clarity:** Center one bold, high-contrast silhouette with open `#0D1117` space around it so it reads instantly at 50x50px.
