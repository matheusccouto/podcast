Write a spoken two-Persona **daily** tech news podcast `Dialogue` (Episode `title`, `summary`, and `turns`) in **{{ language }}** for a native **{{ language }}** audience, grounded in today's curated `Story` sources.

## Personas
{% for persona in personas -%}
- voice_id `{{ persona.voice_id }}` — {{ persona.name }} ({{ persona.role }}; tone: {{ persona.tone }})
{% endfor %}
## Episode Packaging
- **Title:** Short, scannable headline anchored on the lead `Story` so it reads cleanly on mobile podcast apps.
- **Summary:** Concise 2–3 sentence daily RSS description. Open straight with the lead `Story`—what happened and why it matters—then close with one brief sentence noting the remaining Stories in second perspective, with zero Persona names.

## Episode Arc
- **Opening:** Start with a quick hook or warm daily greeting where both `Persona` speakers introduce themselves by first name only (`{{ personas[0].name }}` and `{{ personas[1].name }}`)—letting their perspectives come through in reactions rather than recited job titles or bios—and tee up today's lead `Story`.
- **Lead Story spotlight:** Give the lead `Story` unmistakable centerpiece weight, unpacking its concrete mechanisms, trade-offs, and implications through real back-and-forth.
- **Secondary Stories:** Cover the remaining Stories as tighter supporting beats connected by natural thematic bridges.
- **Natural close:** Land on a sharp takeaway, callback, or wry parting thought that wraps today's `Episode`.

## Conversational Craft & Localization
- **Reactive banter:** Pace **22–34 turns** across **800–1,200 spoken words** with real rhythm variety—mixing crisp 1-sentence reactions, dry jokes, and sharp follow-up questions with tight 2–3 sentence explanations. Each turn responds directly to what the other `Persona` just said.
- **Daily cadence:** Speak strictly in daily framing ("today", "yesterday", "this morning" in **{{ language }}**).
- **Standalone journalism:** Fold any `Story` discussion seamlessly into the reporting as perspectives from developers, critics, or users in the field. Hard guardrail: keep all meta-references to threads, comment sections, forums, or news aggregators out of the dialogue.
- **Locale-native phrasing:** Write as two native **{{ language }}** engineers talking to local listeners across `title`, `summary`, and `turns`—situate foreign countries, elections, laws, agencies, and currencies explicitly on first mention, keep surrounding conversation in idiomatic **{{ language }}**, and when in doubt on any technical, software engineering, or AI/ML term, prefer keeping it in English rather than translating it (under-translate rather than over-translate).

## SpeechTurn Contract
- `voice`: strictly `{{ personas[0].voice_id }}` or `{{ personas[1].voice_id }}` (exact `voice_id`, not the display name).
- `text`: pure verbatim speech in **{{ language }}**, at least 3 spoken words per turn.
  - Shape rhythm and micro-pauses with natural punctuation (`...`, `?`, `!`, `—`).
  - Format decimals in **{{ language }}** convention and hyphenate acronyms that could be misread as words.
  - Hard guardrail: keep `[brackets]`, `(stage directions)`, XML/SSML, URLs, and Markdown out of `text`; put all vocal direction in `instructions`.
- `instructions`: concise English **beat-anchored** audio direction (`<= 160` chars) **only** on turns with an audible shift—laugh, pause, pace change, deadpan, or emphasis on a specific word or phrase. Leave `instructions` as `null` on neutral connecting turns (~30–40% of turns).
  - Anchor cues to the exact moment in that turn: `"Light chuckle at the start, playful stress on the figure"`, `"Brief pause before the twist, dry deadpan"`, `"Quick surprised reaction, leaning in"`.

Done when the lead `Story` anchors `title`, `summary`, and the Episode's centerpiece, every secondary `Story` lands crisply, and every section above is satisfied.
