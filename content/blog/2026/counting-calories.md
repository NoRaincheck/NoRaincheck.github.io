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

The format should be simple to write by hand and easy to parse:

- A day starts on a line beginning with a valid date in `YYYY-MM-DD` format, such as `2026-05-16`. Optional text after the date, such as the day of the week, is ignored. The day's entry continues until the next date line or the end of the file.
- A section heading is optional. Within a day's entry, a standalone line consisting only of a bold or italic label names a section, such as breakfast, lunch, or snack. The section applies to the food items that follow it until another section or date begins.
- A Markdown unordered-list item represents one food or drink. If known, put its calorie estimate as a whole number in parentheses on the item, for example `(320)` for 320 calories. It can appear anywhere on the item, though putting it at the end is easiest to read. An item can be left without an estimate for an LLM to fill in later.
- Other lines, including prose that doesn't start with a date, are commentary and aren't included in the food or calorie data. Blank lines are ignored.

For example:

```markdown
2026-05-16 Saturday
**Breakfast**
- Toast with peanut butter (320)

Had breakfast late.

*Lunch*
- Vegetable soup (250)
```

After an entry is written, an LLM can add approximate calorie estimates where they're missing. A chart can then sum the estimates by day to track intake over time.

# Getting the Data

The datasets are pretty well known, infact official FDC data has these dataset:

- foodnutri-nutrition-data.csv is sourced from: https://foodnutri.com/data
- FNDSS-2021-2023.json is sourced from: https://fdc.nal.gov/download-datasets/

# Lessons and Thoughts

This was an interesting experiment. When you're working with constraints you 'reach' out for unusual solutions. Since I was sticking with github flavoured markdown (actually only needed front-matter extension), there were no 'unusual extensions' available. If there were extensions, I may have opted for `{includes <file.md>}` style pattern which would allow adding formatted tables like via `great_tables` and similar. Instead I simplified it by inserting images. Since this data (which is compiled and built from underlying datasources) isn't meant to be human edit-able, it created a nice 'separation' between and lead it to be easier to edit by hand (and at the same time, a nice generation of the final readable artifacts).
