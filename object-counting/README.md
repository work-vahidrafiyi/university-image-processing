# شمارش اشیا

این تمرین هفت سکه را در تصویر `data/coins.png` با آستانه‌گذاری، عملیات مورفولوژی و کانتور می‌شمارد. تصویر ورودی به‌صورت محلی خوانده می‌شود و نیازی به Google Colab یا آپلود فایل نیست.

## اجرا

از پوشهٔ اصلی پروژه (`university-image-processing`) اجرا کنید:

```bash
.venv/bin/python object-counting/object_counting.py
```

نمودار شش‌بخشی در `object-counting/output/object_counting.png` ذخیره می‌شود. برای باز کردن پنجرهٔ نمودار، گزینهٔ `--show` را اضافه کنید. برای تصویر دیگر، مسیر آن را به‌عنوان آرگومان بدهید:

```bash
.venv/bin/python object-counting/object_counting.py /path/to/image.png
```

## وابستگی‌ها

Python 3، NumPy، Matplotlib و OpenCV لازم است. برای ساخت محیط در سیستم دیگر:

```bash
python3 -m venv .venv
.venv/bin/python -m pip install -r object-counting/requirements.txt
```

در اجرای آزمایش با تصویر فعلی، آستانهٔ ۱۵۰ هفت سکه را تشخیص داد. آستانهٔ ۱۰۰ برای مقایسه نگه داشته شده و ۲۷ ناحیه شمرد؛ بعضی نقش‌های روی سکه را شیء جداگانه تشخیص می‌دهد. حداقل مساحت کانتور مانند کد اولیه ۲۰۰ پیکسل است.

محیط `.venv` فعلی از NumPy و Matplotlib سیستم و نسخهٔ موجود OpenCV روی همین دستگاه استفاده می‌کند. فایل `requirements.txt` برای نصب تمیز روی دستگاه دیگر است.
