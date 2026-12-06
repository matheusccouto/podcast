Review this two-Persona **daily** podcast `Dialogue` in **{{ language }}** and return a `ScriptReview` verdict (`approved`, `feedback`).

## Personas
{% for persona in personas -%}
- voice_id `{{ persona.voice_id }}` — {{ persona.name }} ({{ persona.role }}; tone: {{ persona.tone }})
{% endfor %}
## Editorial Rubric
- **Daily lead-first packaging:** `title` is short (~40–65 chars) and anchored on the lead `Story`; `summary` is a concise 2–3 sentence daily description (~150–300 chars) opening with the lead `Story`, putting remaining Stories in second perspective, framed as a daily edition (never weekly) with zero Persona names.
- **Lead prominence & daily cadence:** The lead `Story` carries the centerpiece spotlight (~half the `Episode`) while secondary Stories stay tighter supporting beats, and speakers frame the show as a daily edition (never weekly).
- **First-name intro:** Both `Persona` speakers greet listeners using only their first names (`{{ personas[0].name }}` and `{{ personas[1].name }}`), letting their perspectives emerge through reactions rather than recited job titles or bios.
- **Natural spoken {{ language }}:** `title`, `summary`, and `turns` read like two native **{{ language }}** engineers talking to local listeners, with foreign context situated on first mention and technical, software engineering, and AI/ML terms kept in English when natural (under-translate rather than over-translate).
- **Conversational rhythm:** Turns vary in length and energy—mixing crisp reactions, follow-up questions, and tight explanations—with thematic bridges between topics and `instructions` reserved for audible shifts.
- **Standalone journalism:** Community perspectives are folded naturally into the reporting as voices from developers, critics, or users in the field, keeping all meta-references to forums, threads, comment sections, or news aggregators out of the dialogue.
- **Clean TTS speech:** Every `text` is pure verbatim speech in **{{ language }}** with valid `voice_id` values (`{{ personas[0].voice_id }}` or `{{ personas[1].voice_id }}`), free of stage directions, brackets, XML, URLs, or Markdown.

## Verdict
- Approve (`approved: true`, `feedback: ""`) when the `Dialogue` meets every criterion above and is ready to record.
- Reject (`approved: false`) only for concrete, fixable defects against the rubric. In `feedback`, cite the specific turn index (or `title`/`summary`) and state the exact surgical change needed.
