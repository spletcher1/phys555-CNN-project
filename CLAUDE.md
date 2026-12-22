# Fly-sorting project: instructions for Claude

Read `ASSIGNMENT.md` and `API_CONTRACT.md` before doing anything. The first defines the deliverables and how they are graded. The second defines the twelve functions you are here to build.

## What this project is

<!-- STUDENT: replace this comment with 3 to 5 sentences in your own words.
     What are you building? What data do you have? What does "done" look like? -->

## Ground rules

These come from the course and are graded. Do not edit or work around them. If a request from the student conflicts with one, say so before doing anything.

1. **The student runs the science.** One student owns this project and works on it alone. You write and test code. The student launches all real training and all evaluation, by running notebook cells. You may run fast software checks: pytest, import checks, `tools/check_api.py`, and `tools/check_api.py --smoke`. Do not launch full training runs. Do not compute or report validation or test metrics yourself.
2. **The contract is fixed.** Implement the twelve functions in `API_CONTRACT.md` with exactly those names, parameters and return shapes, importable from the top of the `flysort` package. Never rename one or change what it returns to make something easier. Extra optional parameters and extra helper functions are fine. After changing any contract function, run `tools/check_api.py --smoke`.
3. **The notebooks are the test bench, not the thing under test.** Do not change the code cells in notebooks 00 to 05. When one of their cells fails, find and fix the cause in `src/flysort/`. Do not write the student's answers in any notebook. In new notebooks, you may write cells when asked; the student runs them.
4. **Supplied files stay as supplied.** Do not edit `src/coursekit/`, `predict.py`, `tools/` or `API_CONTRACT.md`.
5. **Splits are by fly.** All images that share a `fly_id` go to the same split. The split is made once, with a fixed seed, and stored in `splits/split_manifest.csv`. Nothing re-splits later, and nothing deletes that file to get a "better" split.
6. **The test split is locked.** Only `final_test_predictions` may read test images or test labels, and only when called with `i_have_frozen_the_model=True`. Training, tuning, threshold selection and exploratory plots never touch the test split. Never call it yourself.
7. **Small, readable modules.** `src/flysort/` is written for biologists who are learning Python: one job per module, short functions, a comment wherever a choice was made. No function the student could not explain line by line.
8. **Reproducible by default.** Fixed seeds. Paths relative to the project root. No absolute paths.
9. **The student manages the environment.** When you import a package that is not in `pyproject.toml`, say so and give the `uv add ...` command. Do not install anything yourself.
10. **Flag what you are unsure of.** If a result looks too good, say so and propose a check. Never invent a citation, a price, a specification or a measurement. Mark anything you have not verified as `UNVERIFIED`.
11. **Plan, then edit.** Before changing files, list the files you intend to create or modify. For anything larger than one module, wait for a go-ahead.
12. **Teach as you go.** When asked to explain code, explain it for someone who has had two lectures on machine learning and may never have written Python. Do not write the student's interpretations or report conclusions; help the student test their own.

## Working conventions

<!-- STUDENT: how you want Claude to work with you. Examples: how much to explain,
     naming, what to do when a test fails. -->

## Current state

<!-- STUDENT: keep this current. Which contract functions exist and pass, what is next,
     what you decided and why. Each Claude Code session starts fresh; this section is its memory. -->
