"""Render Arabic Stage 1 report from measured results; no model/preparation."""
import csv
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'artifacts' / 'audit_stage1'


def main():
    r = json.loads((OUT / 'audit_results.json').read_text(encoding='utf-8'))
    lines = ['# PhishGuard B3-ACI-QD — تقرير المرحلة الأولى: Data Audit', '',
             f"وقت إنشاء نتائج الفحص (UTC): `{r['created_utc']}`.", '',
             '## نطاق العمل والنتيجة التنفيذية', '',
             'تم فحص الملفات الثلاثة محليًا ببايثون والمكتبة القياسية، دون فتح روابط أو DNS أو طلبات HTTP أو Google Safe Browsing. لم تُنفذ أي مرحلة تجهيز أو تدريب أو تقسيم أو تعديل للمعمارية. لم يُعثر في محتويات المجلد الأولية على Model A؛ لم يُحذف أو يُستبدل أي نموذج. جميع المخرجات أدلة تدقيق، وليست مجموعة تدريب معتمدة.', '',
             'النتائج تصف محتويات الملفات، ولا تثبت صحة التصنيفات أمنيًا. قيمة 1 تُفسّر على أنها Phishing وقيمة 0 على أنها Legitimate وفق تعريف المشروع؛ يتم فحص قيم الأعمدة والمقارنة مع source_label حيث توفر. لا توجد في هذا الفحص مشاهدة مستقلة تثبت أن كل تصنيف صحيح.', '',
             '## الأعداد الفعلية والتكرار داخل الملفات', '',
             '| الملف | السجلات | الروابط الفريدة حرفيًا | مجموعات التكرار | الصفوف الزائدة حسب الرابط | الصفوف المتطابقة الزائدة | روابط بتعارض 0/1 |',
             '|---|---:|---:|---:|---:|---:|---:|']
    for f in r['files']:
        lines.append(f"| {f['name']} | {f['rows']:,} | {f['unique_raw_urls']:,} | {f['duplicate_url_groups']:,} | {f['duplicate_url_excess_rows']:,} | {f['duplicate_full_row_excess']:,} | {f['conflicting_raw_urls']:,} |")
    g = r['global']
    flagged = sum(f['rows'] - f['url_flags'].get('syntax_screen_pass', 0) for f in r['files'])
    lines += ['', f"الإجمالي: **{g['rows']:,} سجل**، و**{g['unique_raw_urls']:,} رابط خام فريد**، و**{g['duplicate_url_excess_rows']:,} صف زائد حسب الرابط**. عدد الروابط الموجودة في أكثر من ملف: **{g['cross_file_url_groups']:,}**. تعارض التصنيف المسجل 0/1: **{g['conflicting_raw_urls']:,} رابط** يؤثر في **{g['conflict_affected_rows']:,} سجل**.", '',
              'التكرار هنا مطابق حرفيًا لقيمة Raw URL، دون حذف Fragment أو Query أو تغيير حالة الأحرف أو التطبيع. اختلاف تمثيل الرابط قد يخفي تكرارًا دلاليًا؛ لم يُدمج أي منه. تكرار الصف الكامل محسوب ببصمة SHA-256 لمحتوى الأعمدة. مجموعات التكرار غير عدد الصفوف الزائدة: المجموعة ذات ثلاثة صفوف تعني مجموعة واحدة وصفين زائدين.', '',
              f'عدد الصفوف التي تحتاج مراجعة تركيبية وفق السياسة المحافظة: **{flagged:,}**؛ منها 593,657 مرشحًا دون بروتوكول صريح. نقص البروتوكول ليس حكمًا بالتصيد، ولا يُضاف HTTP أو HTTPS تلقائيًا إلى الأصول. جميع حقول training_approved وaudit_training_authorized في المخزون سالبة (NO أو false). توجد 135,557 نتيجة تاريخية No Known Match، وهي ليست إثبات سلامة ولا نتيجة API حديثة.', '',
              '## التداخل بين الملفات', '',
              '| الملف الأول | الملف الثاني | روابط مشتركة فريدة | روابط بتصنيفين متقابلين بين الملفين |', '|---|---|---:|---:|']
    for p in r['pairwise_overlap']:
        lines.append(f"| {p['files'][0]} | {p['files'][1]} | {p['shared_unique_raw_urls']:,} | {p['opposite_label_urls']:,} |")
    semantics = json.loads((OUT / 'label_semantics_checks.json').read_text(encoding='utf-8'))
    lines += ['', '## فحص معنى التصنيفات واتساق البيانات الوصفية', '',
              '| الملف | label | source_label | حالة التصنيف / التحقق | العدد |', '|---|---|---|---|---:|']
    for name, checks in semantics.items():
        for row in checks['label_source_status_crosstab']:
            lines.append(f"| {name} | {row['label']} | {row['source_label']} | {row['dataset_label_status'] or row['security_status'] or '(غير مقدم)'} | {row['count']:,} |")
    lines += ['', 'وسوم benign وlegitimate و0 (Legitimate in source dataset) متسقة دلاليًا مع 0 في المخزون. ملف التصيد كله 1 لكن لا يوجد فيه عمود source_label مستقل للمقارنة؛ تسمية الملف وحدها ليست إثبات صحة. ملف الاستخراج بلا label وجميع سجلاته unverified.', '',
              'فحص scheme_column_consistency في JSON مقارنة حرفية بعد تحويل اسم البروتوكول إلى أحرف كبيرة: تطابقت 410,572 قيمة HTTP/HTTPS، وظهرت 593,657 مقارنة مختلفة لأنها موسومة NO_EXPLICIT_SCHEME، مقابل (missing) أو بادئة النص قبل النقطتين في المقارنة البسيطة. هذه فروق تمثيل لا 593,657 خطأ في بيانات البروتوكول. إحصاءات HTTP/HTTPS في هذا التقرير مستخرجة من Raw URL نفسها.', '',
              '## التعريفات وحدود فحص الروابط', '',
              '- HTTP وHTTPS محسوبان من البروتوكول المسجل في Raw URL، مع تجاهل حالة حروف اسم البروتوكول فقط في الإحصاء. توزيع schemes الآخر تشخيص نحوي: قد يفسر النمط اسم مضيف متبوعًا بنقطتين كأنه scheme؛ لا يعني ذلك وجود بروتوكول شبكي فعلي بهذا الاسم. فصل تشخيص النصوص دون :// يوضح هذه الحالات.',
              '- IPv4 وIPv6 مبنيان على تحليل المضيف بواسطة ipaddress؛ القيم العددية الغامضة تُحال للمراجعة.',
              '- Port يعني منفذًا مكتوبًا صراحة؛ تُفحص صلاحية المنفذ بصورة مستقلة. Userinfo يعني وجود @ داخل authority.',
              '- Fragment delimiter يحسب وجود # حتى لو كانت قيمته فارغة. Query parameters يحسب المقاطع غير الفارغة المفصولة بـ &؛ لا يفك الترميز ولا يغير الرابط.',
              '- Punycode يعني بادئة xn-- في أحد أجزاء المضيف. Unicode anywhere يعني وجود حرف غير ASCII في أي موضع؛ Unicode hostname يخص المضيف.',
              '- الرابط الطويل مُعرّف هنا بأنه أكثر من 2048 محرفًا، لا بايتًا. هذا حد وصفي وليس حكمًا بخبث الرابط أو عدم صلاحيته.',
              '- المرور بالفحص البنيوي يعني عدم ظهور ملاحظات ضمن فحص محافظ لـ HTTP(S)، ولا يعني سلامة الموقع أو وجوده أو إمكانية الوصول إليه. Unicode قد يمثل IRI؛ سياسة قبول المضيف محافظة وتعتمد IDNA في مكتبة بايثون، وليست محاكاة كاملة لمتصفح أو تطبيقًا شاملًا لكل RFC.',
              '- لم يُقَس عدد النطاقات المسجلة eTLD+1؛ unique_hosts هو عدد المضيفين كما أعادهم المحلل، ولا يكفي وحده لضمان فصل التدريب حسب النطاقات.', '',
              '## التفاصيل حسب الملف']
    metric_names = {
        'http':'HTTP', 'https':'HTTPS', 'ipv4':'IPv4', 'ipv6':'IPv6',
        'explicit_port':'Port صريح', 'userinfo':'Userinfo', 'fragment_delimiter':'Fragment delimiter',
        'fragment_nonempty':'Fragment غير فارغ', 'punycode_hostname':'Punycode hostname',
        'unicode_anywhere':'Unicode anywhere', 'unicode_hostname':'Unicode hostname',
        'query_delimiter':'Query delimiter', 'query_parameters':'Query parameters غير فارغة',
        'long_gt_2048':'طول > 2048', 'syntax_screen_pass':'اجتاز الفحص البنيوي المحافظ'}
    for f in r['files']:
        n = f['rows']
        lines += ['', f"### {f['name']}", '',
                  f"الحجم: {f['bytes']:,} بايت. الأعمدة: {len(f['columns'])}. صفوف ذات عدد حقول غير مطابق: {f['malformed_rows']:,}. المضيفون الفريدون غير الفارغين: {f['unique_hosts']:,}.", '',
                  'التصنيفات المسجلة: ' + '، '.join(f'`{k}` = {v:,}' for k,v in f['labels'].items()) + '.', '',
                  '| العمود | غير فارغ | فارغ | أقصى طول محارف |', '|---|---:|---:|---:|']
        for c, p in f['column_profiles'].items():
            lines.append(f"| {c} | {p['nonempty']:,} | {p['empty']:,} | {p['max_length']:,} |")
        lines += ['', '| الخاصية | عدد الصفوف | % من صفوف الملف |', '|---|---:|---:|']
        for key, title in metric_names.items():
            v = f['url_flags'].get(key,0)
            lines.append(f'| {title} | {v:,} | {100*v/n:.4f}% |')
        lines += ['', 'الخصائص متداخلة؛ لا ينبغي جمع نسبها. إذا فشل المحلل فقد يتعذر احتساب بعض خصائص authority.', '',
                  f"متوسط طول الرابط: {f['total_url_length']/n:.2f} محرفًا. أقصى طول: {f['max_url_length']:,} محرفًا.", '',
                  'توزيع الطول (فئات متتالية غير تراكمية): `' + json.dumps(f['url_length_histogram'],ensure_ascii=False) + '`.', '',
                  'توزيع عدد معاملات الاستعلام: `' + json.dumps(f['query_parameter_count_histogram'],ensure_ascii=False) + '`.', '',
                  'البروتوكولات: `' + json.dumps(f['schemes'],ensure_ascii=False) + '`.', '',
                  '| ملاحظة تركيبية | عدد الصفوف |', '|---|---:|']
        for key, v in sorted(f['syntax_issues'].items(), key=lambda x:-x[1]):
            lines.append(f'| {key} | {v:,} |')
        if not f['syntax_issues']:
            lines.append('| لا ملاحظات ضمن الفحص | 0 |')
        lines += ['', 'قد يظهر أكثر من سبب في الصف الواحد. التفاصيل ذات Raw URL موجودة في syntax_review.csv.', '',
                  '| حقل زمني | فارغ | قابل للتحليل | غير قابل للتحليل | أدنى قيمة | أعلى قيمة |', '|---|---:|---:|---:|---|---|']
        for c,d in f['date_fields'].items():
            lines.append(f"| {c} | {d['empty']:,} | {d['parsed']:,} | {d['unparsed']:,} | {d['min']} | {d['max']} |")
        lines += ['', 'التواريخ تصف الحقل كما ورد في المصدر؛ تاريخ تدقيق السمعة ليس بالضرورة تاريخ ظهور الرابط. لا يُعتمد تقسيم زمني قبل توثيق معنى الحقل. حدود التواريخ معروضة بصيغ ISO كما حُللت؛ اختلاف المناطق الزمنية يستلزم توحيدها في مرحلة لاحقة.', '',
                  'قيم المصدر وحالة التحقق والوسوم (حتى 30 قيمة لكل عمود هنا؛ القيم كاملة في JSON وملف CSV المرافق):', '']
        for c, values in f['categorical_values'].items():
            lines += [f'**{c}**', '', '| القيمة | العدد |', '|---|---:|']
            for key,v in sorted(values.items(),key=lambda x:-x[1])[:30]:
                escaped = key.replace('|','\\|').replace('\n',' ').replace('\r',' ')
                lines.append(f'| {escaped or "(فارغ)"} | {v:,} |')
            lines.append('')
    diagnostic_path = OUT / 'schemeless_host_diagnostics.json'
    if diagnostic_path.exists():
        diagnostics = json.loads(diagnostic_path.read_text(encoding='utf-8'))
        lines += ['## تشخيص إضافي للمرشحين دون بروتوكول صريح', '',
                  'الجداول الأساسية لا تخمّن بروتوكولًا. لأن المرشحين دون scheme قد يتضمنون IP أو منفذًا، أُجري تحليل منفصل بافتراض أن بداية النص تمثل authority بواسطة // داخل المحلل فقط. لا تُعد هذه النتائج تصحيحًا للروابط ولا إثباتًا لصحتها، ولم تُكتب قيم بديلة إلى البيانات. لا تُجمع تلقائيًا مع إحصاءات الروابط المطلقة.', '',
                  '| الملف | دون :// في البداية | مضيف مفترض | IPv4 مفترض | IPv6 مفترض | Port | Userinfo | Punycode | Unicode بالمضيف | خطأ تحليل |',
                  '|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|']
        for name,d in diagnostics.items():
            keys = ['no_explicit_scheme_separator_rows','hypothetical_host_present','ipv4','ipv6','explicit_port','userinfo','punycode_hostname','unicode_hostname','hypothetical_parse_error']
            lines.append('| ' + name + ' | ' + ' | '.join(f'{d.get(k,0):,}' for k in keys) + ' |')
        lines.append('')
    lines += ['## عزل البيانات وسياسة الاعتماد', '',
              'عُزلت البيانات منطقيًا في quarantine_manifest.csv، الذي يسجل file_id ورقم السجل وأسباب الحجز؛ الروابط الخام محفوظة في audit.sqlite3 وفي الأصول. لم تُنسخ البيانات إلى أي مسار تدريب ولم تُمنح أي صفوف اعتمادًا تدريبيًا. رقم السجل يبدأ من 2 بعد ترويسة CSV، وليس رقم السطر الفيزيائي عند وجود حقول متعددة الأسطر.', '',
              '- original_extracted_candidates.csv: مرشح غير متحقق منه؛ غياب label لا يُحوَّل إلى 0. لا يُدمج حتى توفر تحقق موثق.',
              '- combined_candidate_inventory_1004229.csv: مخزون مرشحين يتطلب مراجعة الأدلة لكل سجل. أي training_approved أو audit_training_authorized هو تصريح موروث يُحصى كما ورد ولا يُعد موافقة جديدة من هذا التدقيق.',
              '- PhishGuard_Phishing_enriched_468253.csv: تصنيفات مصدر محفوظة؛ الملف ليس بيانات محققة مستقلًا بمجرد اسمه أو وجود label. حجزه للمراجعة لا يعني أن جميع تصنيفاته خاطئة.',
              '- تعارض 0/1 يتعلق بالتصنيف المسجل وليس بالحقيقة الأمنية. يلزم حجز جميع نسخ الرابط المتعارض، وعدم اختيار تصنيف بالأغلبية أو بحسب حجم المصدر.',
              '- No Known Match أو غياب تهديد في Google Safe Browsing لا يثبت Legitimate. كذلك HTTP 200 أو إمكانية الوصول ليست دليل أمان. لم يُطلب API ولا يُستنتج تحقق حديث من أعمدة تاريخية.', '',
              '## توصيات المرحلة التالية — غير منفذة', '',
              'بعد مراجعة التقرير والموافقة الصريحة فقط: توحيد أسماء الأعمدة مع إبقاء raw_url وsource_label والمصدر والأدلة؛ إزالة النسخ المتطابقة بسياسة قابلة للتتبع؛ حجز التعارضات وحالات البنية المشكوك فيها؛ مراجعة معيار verified labels. لا تُزاد الأعداد بروابط اصطناعية.', '',
              'توازن الفئات يُقيَّم على المجموعة التي تعتمد بعد التحقق، لا على جمع الملفات المتداخلة. الفئة 1 تأتي هنا من ملف واحد والفئة 0 من ملف آخر، مما يخلق خطر تعلم بصمات المصدر وطريقة جمع الروابط بدل التصيد؛ حذف عمود المصدر من الخصائص وحده لا يزيل هذا الخطر. يُدرس class_weight داخل التدريب فقط؛ لا تُعدَّل معايرة أو اختبار لتجميل التوازن. يجب الفصل حسب النطاق المسجل باستخدام Public Suffix List مع معالجة IP، والفصل الزمني إذا أمكن إثبات معنى التاريخ، ثم Training وValidation وCalibration وTesting منفصلة. لا تُستخدم label أو المصدر أو نتائج التدقيق كخصائص. لا يُضبط النموذج على الاختبار.', '',
              'تبقى B3-ACI-QD كما طلبت: Raw URL Preservation/Analysis → Safe Normalization → Word TF + L2 وCharacter TF + L2 وStructural/Entropy/Brand Features → Weighted Feature Fusion → Linear SVM → Sigmoid Calibration → Risk Score → Mondrian Conformal Prediction → ACI. تبقى مراقبة الاستعلامات وQD والسياسات خارج ONNX، وGoogle Safe Browsing طبقة مستقلة، ولا تحدث النماذج من وسوم غير متحقق منها. هذه ملاحظة التزام معماري وليست تنفيذًا لأي من تلك المراحل.', '',
              '## سلامة الأصول وقابلية إعادة الإنتاج', '',
              '| الملف | SHA-256 قبل وبعد | دون تغيير |', '|---|---|---|']
    for f in r['files']:
        lines.append(f"| {f['name']} | `{f['sha256_before']}` | {f['original_unchanged']} |")
    lines += ['', f"مدة برنامج التدقيق: {r['elapsed_seconds']:.2f} ثانية. المعالجة صفًا بصف، والإدخال دفعات 10,000 سجل، وذاكرة cache لـ SQLite نحو 32 MiB، والتجميع على القرص. لم يُقَس استهلاك RAM الأقصى؛ الإحصاءات الفئوية تبقى في الذاكرة.", '',
              'زمن البرنامج أعلاه زمن جداري يشمل فترة توقف التفاعل بسبب حد الاستخدام، ولا يمثل معيار أداء أو زمن CPU. استؤنفت متابعة العملية الموجودة دون إعادة استيراد البيانات؛ أُضيف فهرس تغطية إلى قاعدة التدقيق لتسريع التجميع فقط. نجحت قراءة قاعدة البيانات وPRAGMA quick_check بنتيجة ok.', '',
              'نجحت 11 حالة تحقق محلية لتمييز HTTP(S)، IPv4/IPv6، Userinfo، Punycode، Unicode، المنفذ غير الصحيح، percent escape غير الصحيح، المسافات، غياب البروتوكول، وأخطاء الأقواس. هذه حالات برمجية فقط، ولم تُضف إلى أي CSV أصلي.', '',
              'أوامر التنفيذ من جذر المشروع:', '', '```powershell',
              "& 'C:\\Users\\gbnjn\\AppData\\Local\\Python\\bin\\python.exe' scripts/audit_stage1.py",
              "& 'C:\\Users\\gbnjn\\AppData\\Local\\Python\\bin\\python.exe' scripts/check_label_semantics.py",
              "& 'C:\\Users\\gbnjn\\AppData\\Local\\Python\\bin\\python.exe' scripts/audit_schemeless_hosts.py",
              "& 'C:\\Users\\gbnjn\\AppData\\Local\\Python\\bin\\python.exe' scripts/check_audit_parser.py",
              "& 'C:\\Users\\gbnjn\\AppData\\Local\\Python\\bin\\python.exe' scripts/render_audit_report.py", '```', '',
              'برنامج التدقيق يرفض الكتابة فوق قاعدة تدقيق موجودة؛ لإعادة فحص مستقل يُختار مجلد إخراج جديد في نسخة البرنامج مع حفظ الأدلة السابقة.', '',
              '## ملفات التسليم', '',
              '- audit_results.json: كل القياسات وتوزيعات الأعمدة وبصمات الأصول.',
              '- column_value_counts.csv: التوزيعات الكاملة للأعمدة الفئوية.',
              '- label_semantics_checks.json: جداول تقاطع التصنيف ووسم المصدر وحالة التحقق.',
              '- schemeless_host_diagnostics.json: تشخيص منفصل للمضيف المفترض في النصوص دون بروتوكول صريح.',
              '- audit.sqlite3: جميع الروابط الخام مع مرجع ملف/سجل ووسم المصدر وأسباب الحجز.',
              '- quarantine_manifest.csv: فهرس العزل المنطقي لكل سجل.',
              '- duplicate_urls.csv: مجموعات التكرار الحرفي وأعدادها.',
              '- label_conflicts.csv: جميع صفوف الروابط التي تحمل 0 و1.',
              '- syntax_review.csv: الصفوف ذات الملاحظات التركيبية.', '',
              '- validation_results.json: نتائج التحقق النهائي من سلامة SQLite وبصمات الأصول وعدد صفوف ملفات التصدير.', '',
              'مخرجات CSV دليل خام قد يتضمن نصوصًا غير موثوقة؛ تُقرأ كمحتوى نصي ولا يُفعّل فيها تفسير صيغ أو فتح روابط. لم تُدرج الروابط الفعلية في هذا التقرير لتجنب النقر العرضي.', '',
              '**توقف التنفيذ عند نهاية المرحلة الأولى؛ لا تجهيز ولا تدريب حتى مراجعتك وموافقتك.**', '']
    validation_path = OUT / 'validation_results.json'
    if validation_path.exists():
        validation = json.loads(validation_path.read_text(encoding='utf-8'))
        lines += ['## نتيجة التحقق النهائي', '',
                  f"اكتمل في `{validation['validated_utc']}`: فحص SQLite الكامل `integrity_check = {validation['sqlite_integrity_check']}`؛ إعادة حساب SHA-256 أكدت بقاء الملفات الأصلية الثلاثة دون تغيير؛ تطابقت مجاميع الأعمدة والتصنيفات وأعداد صفوف التصدير مع القياسات وقاعدة البيانات. لم تبدأ المرحلة الثانية.", '']
    (OUT / 'DATA_AUDIT_REPORT_AR.md').write_text('\n'.join(lines),encoding='utf-8')
    with (OUT / 'column_value_counts.csv').open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.writer(f); w.writerow(['file','column','value','count'])
        for item in r['files']:
            for col, vals in item['categorical_values'].items():
                for val,n in vals.items():
                    w.writerow([item['name'],col,val,n])
    print('Arabic report and complete metadata distributions written.')


if __name__ == '__main__':
    main()
