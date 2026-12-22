FROM python:3.13-slim
WORKDIR /bot
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY app app
COPY data data
RUN useradd --create-home bot && mkdir /state && chown bot /state
USER bot
ENV DB_PATH=/state/bot.sqlite3
VOLUME /state
CMD ["python", "-m", "app.telegram_bot"]
