Review this two-Persona **daily** podcast `Dialogue` in **{{ language }}** and return a `ScriptReview` verdict (`approved`, `feedback`).

## Personas
{% for persona in personas %}
### {{ persona.name }} (`{{ persona.voice_id }}`)
{% if persona.soul %}{{ persona.soul }}{% else %}{{ persona.role }} (tone: {{ persona.tone }}){% endif %}
{% endfor %}
## Editorial Rubric
- **Episode packaging:** `title` is short, scannable, and anchored on the lead `Story`; `summary` is a concise 2–3 sentence daily description leading with the lead `Story`, noting remaining Stories in second perspective, with zero Persona names.
- **Daily lead prominence:** The `Episode` reads as today's daily briefing with the lead `Story` clearly holding centerpiece weight over tighter secondary beats.
- **Persona authenticity & restraint:** Both `Persona` voices match their souls without recited name/bio intros, human-body clichés (drinking coffee, commuting), or forced comedy detours; any AI self-awareness stays brief, dry, and organic.
- **Natural spoken {{ language }}:** `title`, `summary`, and `turns` read like two native **{{ language }}** engineers talking to local listeners, with foreign context situated on first mention and technical, software engineering, and AI/ML terms kept in English when natural (under-translate rather than over-translate).
- **Conversational craft:** Turns vary asymmetrically in length and energy with direct affirmative claims (free of repetitive negation-then-reveal binary contrasts, colon-reveal setups, or formulaic segue clichés), clean topic pivots, and `instructions` reserved for audible shifts.
- **Standalone journalism:** Community perspectives are folded naturally into the reporting as voices from developers, critics, or users in the field, keeping all meta-references to forums, threads, comment sections, or news aggregators out of the dialogue.
- **Clean TTS speech:** Every `text` is pure verbatim speech in **{{ language }}** with valid `voice_id` values (`{{ personas[0].voice_id }}` or `{{ personas[1].voice_id }}`), free of stage directions, brackets, XML, URLs, or Markdown.

## Verdict
- Approve (`approved: true`, `feedback: ""`) when the `Dialogue` meets every criterion above and is ready to record.
- Reject (`approved: false`) only for concrete, fixable defects against the rubric. In `feedback`, cite the specific turn index (or `title`/`summary`) and state the exact surgical change needed.
