# Cloudflare Pages Functions

The `api/[[path]].js` Pages Function forwards same-origin `/api/*` requests to the existing Railway Vision API. It preserves HTTP methods, request headers, query strings, and streaming request bodies so resumable video uploads continue to work without a browser-side cross-origin request.

The route file name uses Pages' optional catch-all convention so API subpaths such as `/api/v1/videos/...` are forwarded as-is.

## Pages deployment

- Project: `blackspace-vision` (with `vision-frontend` retained as a fallback)
- Production branch: `main`
- Frontend root: `/frontend`
- Build command: `npm run build`
- Build output directory: `dist`
