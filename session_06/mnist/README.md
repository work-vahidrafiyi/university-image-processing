# تشخیص ارقام دست‌نویس با CNN

برای دیدن کد و خروجی‌ها بدون آموزش دوباره، [نوت‌بوک اجراشده](01-MNIST-CNN.ipynb) را باز کنید. دقت روی ۱۰ هزار تصویر آزمون ۹۹٫۲۴٪ بود و مدل ۷۶ اشتباه داشت.

- [گزارش آموزش و آزمون](outputs/digits.log)
- [نمونه‌های ارقام](outputs/digits0.png)
- [دقت و خطا در پنج دور](outputs/digits1.png)
- [ماتریس درهم‌ریختگی](outputs/digits2.png)
- [پیش‌بینی‌های درست](outputs/digits3.png) و [پیش‌بینی‌های اشتباه](outputs/digits4.png)
- [مقایسهٔ شش تنظیم شبکه](experiments/scores.txt) و [نمودار آزمایش ده‌دوره‌ای](experiments/learning.png)
- [شرح فارسی کد](digits.fa)

از ریشهٔ پروژه با دستور زیر برنامه را اجرا کنید. داده‌ها از فایل محلی mnist/cache/datasets/mnist.npz در پوشهٔ session_06 خوانده می‌شوند.

```bash
.venv/bin/python session_06/first.py
```

کد اصلی اجرای قبلی در digits.py حفظ شده است. برای تولید نمودارهای تازه کنار این فایل، از ریشهٔ پروژه اجرا کنید.

```bash
cd session_06/mnist
KERAS_HOME="$PWD/cache" MPLBACKEND=Agg ../../.venv/bin/python run.py digits > new_run.log
```

وزن‌های اجرای قبلی ذخیره نشده‌اند. اجرای مجدد آموزش را از ابتدا شروع می‌کند. خروجی‌های قبلی در outputs باقی می‌مانند.
