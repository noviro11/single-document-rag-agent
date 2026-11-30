# Frontend image: build the React app, then serve it with `vite preview`, which also runs the
# /api -> backend proxy from vite.config.js (BACKEND_URL is set in docker-compose.yml).
FROM node:24-alpine

WORKDIR /app

# Install dependencies first (cached layer), exactly as locked in package-lock.json (`npm ci`).
COPY package.json package-lock.json ./
RUN npm ci

COPY . .
RUN npm run build          # -> optimized static files in dist/

EXPOSE 5173
CMD ["npx", "vite", "preview", "--host", "0.0.0.0", "--port", "5173"]
