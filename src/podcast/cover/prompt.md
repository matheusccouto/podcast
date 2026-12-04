Create a square 1:1 podcast episode cover in the exact editorial visual identity of the reference master cover: dark matte charcoal background, subtle grain texture, and the git-diff `+ DAILY` / `- DIFF` / `EM PORTUGUÊS` brand palette (forest green with bright green accent, deep crimson with bright coral-red accent, and crisp off-white typography).

## Episode Context

- Language: {{ language }}
- Episode title: {{ title }}
- Lead story: {{ lead_title }}
- Summary: {{ summary }}
{% if lead_facts %}- Lead story facts:
{% for fact in lead_facts %}  - {{ fact }}
{% endfor %}{% endif %}

## Composition

1. **Top masthead**: Place a compact version of the reference `+ DAILY` / `- DIFF` / `EM PORTUGUÊS` masthead across the upper safe zone, preserving its git-diff color bars and typography.
2. **Central focal illustration**: Render one bold, high-contrast conceptual editorial illustration in the center representing the lead story's core technical concept, using clean geometric shapes and the show's green, coral-red, and off-white accent palette on the dark charcoal ground.
3. **Episode headline**: Set a short, bold 2-4 word headline in {{ language }} below the illustration summarizing the lead story, using uppercase geometric sans-serif lettering in high-contrast off-white with accurate spelling and diacritics.
4. **Center safe zone**: Keep the masthead, focal illustration, and headline cleanly inside the central 80% safe zone with generous dark margins on all four sides.

## Completion Criteria

- Matches the reference cover's dark charcoal palette, typography, and git-diff masthead identity.
- Features one unmistakable central conceptual illustration grounded in the lead story.
- Displays a 2-4 word {{ language }} headline with exact orthography and high contrast.
- Remains crisp, uncluttered, and legible when scaled down to a 50x50px mobile thumbnail.
