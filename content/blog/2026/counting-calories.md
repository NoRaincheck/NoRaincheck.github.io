---
title: Counting Calories and Being Honest with Yourself
date: 2026-12-04
tags: ["health", "calorie-counting", "personal-reflection", "LLM"]
---

# Counting Calories and Being Honest with Yourself

One thing that's hard is being honest with yourself. It's easy to delude yourself into thinking you're being 'productive' or that you've 'read' something. This is becoming even more evident with AI nowadays.

Counting calories is another example. It's easy to overeat by snacking or to tell yourself that this meal is 'just a small meal'. Whilst obsessive logging may not be for everyone, doing it once in a while forces you to confront just _how much_ you're eating and how many calories things actually contain.

Recently, I've been confronted with this reality: 'snacking' on peanut butter and having larger lunches have inevitably made me put on weight. It's something I'm aiming to address now.

## What about Apps and Monitoring?

There's a temptation to build something to monitor my intake, and yeah, I'll probably start a small text-based app with a CLI for that.

I recall having a lot of success with MyFitnessPal many years ago, but the bloat in mobile apps—and the overkill for my lifestyle—makes me think it's unnecessary.

# Calorie Counting Format

In this day of AI, it's probably easy to come up with a simple logging format and have AI fill in the gaps (with skills or rules) to count the calories. That's broadly what I'm going to aim to do.

I also want to make it 'Markdown'-friendly so that it parses correctly.

General principles:

- An entry starts with a date in ISO format, e.g. `2026-05-16`. Additional detail, such as the day of the week, can follow the date. Any text after the date can be ignored; there's nothing important there.
- Prose that doesn't start with the date is ignored and treated as commentary.
- A line that's completely bold or italicized is treated as a section (e.g. lunch, breakfast, snack).
- An unordered list is treated as a list of foods. The only special feature is that parentheses `()` must contain the calorie count. They can appear anywhere, though conventionally they're at the end.

After an entry is written, an LLM can fill in the calorie counts (there's no need to be too specific). The format is simple enough that it should be easy to draw a chart later and track calorie intake over time.

