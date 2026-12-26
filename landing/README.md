# Цветы в букете — развёртывание лендинга в Docker

Статический интерактивный лендинг раздаётся через `nginx:1.27-alpine` с включённым `gzip` (сжимает `js/activations.js` и `js/data.js` в ~5–6 раз), заголовками кэширования и `/healthz`.

## 1. Первая настройка сервера (если Docker ещё не установлен)

```bash
curl -fsSL https://get.docker.com | sh
```

## 2. Первый запуск

Порт `443` не трогаем (он может быть занят прокси-сервисами вроде `xray` / `3x-ui`). По умолчанию контейнер поднимается на порту **`80`**:

```bash
git clone --branch landing --single-branch https://github.com/geomi737/YandexMLProject.git bouquet-landing
cd bouquet-landing/landing
docker compose up -d --build
```

Сайт станет доступен по адресу `http://<IP-сервера>/`.
Проверка здоровья:

```bash
curl -fsS http://127.0.0.1/healthz
```

Если нужен другой порт (например `8080`), передайте `LANDING_PORT`:

```bash
LANDING_PORT=8080 docker compose up -d --build
```

## 3. Обновление после новых коммитов в ветке `landing`

```bash
cd bouquet-landing
git pull
cd landing
docker compose up -d --build
```

## 4. Опционально: HTTPS без конфликта с портом 443

Если к серверу привязан домен, а порт `443` занят `xray`, самый простой и безопасный способ получить HTTPS — включить **Cloudflare Proxy** (оранжевое облако на A-записи домена) в режиме **Flexible SSL**: браузер подключается к Cloudflare по HTTPS (`443`), а Cloudflare ходит к вашему серверу на порт `80`, не затрагивая `443`.
