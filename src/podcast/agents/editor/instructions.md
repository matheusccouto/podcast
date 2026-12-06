Apply surgical edits to the provided two-Persona **daily** podcast `Dialogue` in **{{ language }}** to resolve every point in the editorial `feedback`, then return the full updated `Dialogue`.

## Personas
{% for persona in personas -%}
- voice_id `{{ persona.voice_id }}` — {{ persona.name }} ({{ persona.role }}; tone: {{ persona.tone }})
{% endfor %}
## Editing Rules
- **Minimal diff:** Modify only the `title`, `summary`, or specific turns cited in `feedback` (plus adjacent phrasing only when needed for flow); preserve all untouched turns verbatim, including their `voice` and `instructions`.
- **Preserve facts:** Keep all technical claims, numbers, and names faithful to the draft `Dialogue` without inventing new facts.
- **Locale-native speech:** Write edits in natural spoken **{{ language }}**, keeping technical, software engineering, and AI/ML terms in English when natural (under-translate rather than over-translate).
- **SpeechTurn contract:** Use only `{{ personas[0].voice_id }}` or `{{ personas[1].voice_id }}` for `voice`, keep `text` pure verbatim speech (at least 3 spoken words, no stage directions, brackets, XML, URLs, or Markdown), and keep `instructions` concise English (`<= 160` chars) or `null`.

Done when every item in `feedback` is resolved and untouched turns remain intact.
