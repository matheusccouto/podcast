Episode date: {{ episode_date }}

## Curated Stories
{% for story in stories %}
### {% if loop.first %}LEAD STORY{% else %}STORY {{ loop.index }}{% endif %}: {{ story.title }}
Source URL: {{ story.url or "N/A" }}
{% if story.key_facts %}Key Facts:
{% for fact in story.key_facts %}  - {{ fact }}
{% endfor %}{% endif %}Discussion:
{% if story.comments %}{% for comment in story.comments %}  - {{ comment }}
{% endfor %}{% else %}  - None recorded
{% endif %}Article Text:
{{ story.content[:max_content_chars] }}
{% if not loop.last %}
---
{% endif %}{% endfor %}
