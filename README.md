# chizkidd.github.io

Source for my [blog](https://chizkidd.github.io/): posts on ML, DL, RL and LLMs, plus course notebooks and projects. It is a [Jekyll](https://jekyllrb.com/) site served by GitHub Pages from `main`.

## Layout

| Path | What it is |
|---|---|
| `_posts/` | Blog posts (Markdown). Front matter: `title`, `tags` (e.g. `[Attention, LLMs]`, used for `/posts/` filter pills), `date`, `excerpt`, optional `mathjax: true`, `comments: true`, `image` (for link previews). |
| `index.html`, `posts.html`, `courses.html`, `projects.html`, `about.md` | Pages. A page with `includelink: true` shows up in the header menu (`about.md` is currently excluded in `_config.yml`). |
| `_data/projects.yml`, `_data/courses.yml` | Every entry on `/projects/` and `/courses/`. The home page's paper reproductions and featured projects come from `projects.yml` too. |
| `_layouts/`, `_includes/` | Page templates and partials (header, footer, post list item, project rows and cards, comments, MathJax, Mermaid, callouts, reading time, head tags). |
| `css/theme.css` | Light and dark colour variables, shared by the blog, the header and the course landing pages. |
| `css/header.css` | Header styles, shared with the course sites. |
| `css/main.css` | Everything else. |
| `nav.js`, `dark-mode.js`, `scroll-to-top.js` | Header menu, theme toggle, back-to-top button. |
| `assets/writing.js`, `search.json` | `/posts/` topic filters and lazy-loaded full-text search with match highlighting and body snippets. |
| `assets/post-ux.js` | Post reading UX: copy-code buttons, hover `#` heading anchors, image zoom, reading progress, and keyboard access to wide code blocks and tables. |
| `assets/images/projects/` | Screenshots used on the project cards. |
| `header-fragment.html`, `header-loader.js` | The blog header, fetched by the course sites so they always match. |
| `404.html`, `sitemap.xml`, `robots.txt` | Not-found page and search-engine files. |

## Add a project or course

Add three lines under a group in `_data/projects.yml` or `_data/courses.yml`:

```yaml
    - name: My Tool
      url: https://example.com
      text: One sentence.
```

Optional: `links` (extra links), `number` and `unit` (a result shown on the right; put its caveat in `text`), and `image` with `alt` (shows the project as a card). In the "Applications and tools" group, a card also appears on the home page. The top of `projects.yml` has examples.

## Course sites

The course repos are built by one shared workflow here, `.github/workflows/notebooks-site.yml`, with `scripts/build_course_index.py` and `assets/course-index.css` for the landing pages. Each course repo only has a small caller workflow and a `course.yml`.

- Changes to the header, CSS or loader go live for every course site with the normal Pages build.
- Changes to `notebooks-site.yml` or `scripts/**` trigger `redeploy-courses.yml`, which re-runs the deploy in the repos. It needs the repo secret `COURSES_DEPLOY_TOKEN` (fine-grained token, Actions read/write on all the repos). `token-expiry-check.yml` opens an issue before that token expires.

## Run locally

```sh
gem install jekyll
jekyll serve
```

Then open http://localhost:4000/.
