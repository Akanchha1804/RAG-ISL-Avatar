FROM node:24-alpine AS build

WORKDIR /app

# npm ci, not install: package-lock.json is committed and production must use
# the locked resolution.
COPY package*.json ./
RUN npm ci

COPY . .

# Same-origin by default (nginx proxies /api, /animations, /avatar, etc.).
# Set VITE_API_URL only when the API lives on a different host.
ARG VITE_API_URL=""
ENV VITE_API_URL=$VITE_API_URL

RUN npm run build

FROM nginx:alpine

COPY --from=build /app/dist /usr/share/nginx/html
COPY nginx.conf /etc/nginx/conf.d/default.conf

HEALTHCHECK --interval=30s --timeout=5s --start-period=10s --retries=3 \
    CMD wget -qO- http://127.0.0.1/ >/dev/null || exit 1

EXPOSE 80
CMD ["nginx", "-g", "daemon off;"]
