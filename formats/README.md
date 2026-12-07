# Format lab (side project)

What happens to Elitedivisionen if a team match is played as, say, 8 × 7p or
12 × 5p instead of 4 × 17p? Standalone: shares nothing with `bgsim/` except a
snapshot of the twelve team strengths (`strengths.json`, no team names).

```
python3 formats/simulate.py   # needs numpy; under a minute; writes formats/results.json
python3 formats/build.py      # writes docs/formats/index.html
```

Assumptions and method are described in `simulate.py` and on the page.
