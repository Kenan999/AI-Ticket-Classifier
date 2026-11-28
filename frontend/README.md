# Frontend

- index.html, app.js, styles.css: main application shell and shared layout.
- runtime-config.js: API locations.
- customer-chat/: customer conversation page, chat.js, chat.css and chat assets.
- support-dashboard/: staff ticket dashboard behavior.
- settings/: provider and local-model selectors.
- assets/providers/: shared provider/model icons.

Serve this directory as the web root. Script asset URLs are resolved relative to
the containing HTML page. This reorganization preserves chat and classification behavior.
