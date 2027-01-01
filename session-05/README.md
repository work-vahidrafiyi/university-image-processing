# تمرین‌های جلسهٔ ۵ — یادگیری ماشین و دسته‌بندی تصویر

[جزوهٔ جلسهٔ ۵](slides.pdf)

## تمرین‌ها

| شماره | منبع | فایل تمرین | خروجی |
| --- | --- | --- | --- |
| ۱ | تمرین هفتهٔ آینده | [انتخاب معیار ارزیابی](01-evaluation-metrics/evaluation-metrics.md) | صورت سؤال و پاسخ در همان فایل |
| ۲ | اسلاید ۱۱ | [طبقه‌بندی ارقام با SVM](02-svm-digits/svm_digits.py) | [دقت آزمون](02-svm-digits/output.txt) |
| ۳ | اسلاید ۱۳، سؤال ۱ | [بارگذاری digits](03-load-digits/load_digits_data.py) | [ابعاد تصاویر و برچسب‌ها](03-load-digits/output.txt) |
| ۴ | اسلاید ۱۳، سؤال ۲ | [تقسیم داده به آموزش و آزمون](04-split-digits/split_digits_data.py) | [ابعاد دو مجموعه](04-split-digits/output.txt) |
| ۵ | اسلاید ۱۳، سؤال ۳ | [محاسبهٔ Accuracy](05-digits-accuracy/digits_accuracy.py) | [دقت آزمون](05-digits-accuracy/output.txt) |
| ۶ | اسلاید ۱۴، تمرین ۱ | [ارزیابی Logistic Regression](06-logistic-regression/logistic_regression_digits.py) | [دقت، ماتریس درهم‌ریختگی و تحلیل خطا](06-logistic-regression/output.txt) |
| ۷ | اسلاید ۱۴، تمرین ۲ | [تحلیل دقت در دادهٔ نامتوازن](07-imbalanced-defects/imbalanced-defects.md) | صورت سؤال و پاسخ در همان فایل |
| ۸ | اسلاید ۱۵ | [مینی‌پروژهٔ تشخیص رقم](08-digits-mini-project/digits_mini_project.py) | [مقایسهٔ متنی](08-digits-mini-project/output.txt) و [تصویر نتیجه](08-digits-mini-project/digit_classification.png) |

اسلاید ۱۳ جواب سه سؤال کدنویسی را هم دارد. اسلاید ۱۵ مینی‌پروژه را معرفی می‌کند و اسلاید ۱۶ منابع تصاویر را فهرست می‌کند.

## اجرا

از پوشهٔ اصلی پروژه اجرا کنید. دادهٔ `digits` همراه scikit-learn است و از روی دستگاه بارگذاری می‌شود.

```bash
.venv/bin/python -m pip install -r session-05/requirements.txt
.venv/bin/python session-05/02-svm-digits/svm_digits.py
.venv/bin/python session-05/03-load-digits/load_digits_data.py
.venv/bin/python session-05/04-split-digits/split_digits_data.py
.venv/bin/python session-05/05-digits-accuracy/digits_accuracy.py
.venv/bin/python session-05/06-logistic-regression/logistic_regression_digits.py
.venv/bin/python session-05/08-digits-mini-project/digits_mini_project.py
```

اگر محیط مجازی را هنوز نساخته‌اید، ابتدا `python3 -m venv .venv` را اجرا کنید.

## نتایج اجرا

- **اسلاید ۱۱** با SVM خطی، ۳۵۲ پیش‌بینی درست از ۳۶۰ نمونهٔ آزمون داشت. مقدار چاپ‌شده `0.9777777777777777` است.
- **اسلاید ۱۳** مجموعه‌داده ۱۷۹۷ تصویر ۸×۸ دارد. پس از تقسیم، ۱۴۳۷ نمونه در آموزش و ۳۶۰ نمونه در آزمون قرار می‌گیرند. دقت Logistic Regression برابر ۹۵٫۸۳٪ است.
- **اسلاید ۱۴، تمرین ۱** دقت Logistic Regression برابر ۹۵٫۸۳٪ است. رقم‌های ۸ و ۱ به‌ترتیب با ۵ و ۴ خطا بیشترین اشتباه را دارند. در چهار نمونه، رقم واقعی ۸ بود و مدل آن را ۱ تشخیص داد.
- **اسلاید ۱۵** مینی‌پروژه یک تصویر واقعی از `digits` را پیش از تقسیم داده کنار می‌گذارد. در مجموعهٔ آزمون مشترک، دقت Logistic Regression برابر ۹۵٫۵۶٪ و دقت SVM خطی ۹۷٫۷۸٪ است. هر دو مدل رقم تصویر کنارگذاشته‌شده را به‌درستی ۸ تشخیص دادند.

ماتریس‌های درهم‌ریختگی و تصویر نمونه کنار اسکریپت مینی‌پروژه ذخیره می‌شوند. برای نمایش پنجرهٔ شکل، `--show` را به دستور اجرای مینی‌پروژه اضافه کنید.
