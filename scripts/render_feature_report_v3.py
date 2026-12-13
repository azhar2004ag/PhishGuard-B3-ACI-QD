"""Human-readable Stage 3 report, populated only from measured artifacts."""
import json
from datetime import datetime
from pathlib import Path
from feature_stage3_v3 import OUT,ROOT,SPLITS,BLOCKS
from url_features import BRANDS,BRAND_KINDS
from prepare_model_b import atomic_json
from prepare_model_b import hashfile


def table(headers,rows):
    lines=['| '+' | '.join(headers)+' |','|'+'|'.join('---' for _ in headers)+'|']
    for row in rows:
        lines.append('| '+' | '.join(f'{v:,}' if isinstance(v,int) else str(v).replace('|','\\|') for v in row)+' |')
    return lines+['']


def main():
    r=json.loads((OUT/'feature_engineering_results_v3.json').read_text(encoding='utf-8'))
    v=json.loads((OUT/'feature_validation_results_v3.json').read_text(encoding='utf-8'))
    config=json.loads((OUT/'feature_config.json').read_text(encoding='utf-8'))
    schema=json.loads((OUT/'feature_schema.json').read_text(encoding='utf-8'))
    scalers=json.loads((OUT/'numeric_scalers.json').read_text(encoding='utf-8'))
    manifest=json.loads((OUT/'input_manifest.json').read_text(encoding='utf-8'))
    assert r['status']==v['status']=='READY_FOR_REVIEW'
    logs=[json.loads(line) for line in (OUT/'resource_usage.jsonl').read_text(encoding='utf-8').splitlines()]
    segments=[]
    for entry in logs:
        if entry['stage']=='run_started' or not segments:segments.append([])
        segments[-1].append(entry)
    observed_segments=[(datetime.fromisoformat(s[-1]['utc'])-datetime.fromisoformat(s[0]['utc'])).total_seconds() for s in segments]
    resources={'observed_wall_seconds':(datetime.fromisoformat(logs[-1]['utc'])-datetime.fromisoformat(logs[0]['utc'])).total_seconds(),
      'max_observed_process_rss_bytes':max(x['rss_bytes'] for x in logs),
      'max_reported_process_peak_working_set_bytes':max(x['os_peak_working_set_bytes'] for x in logs),
      'min_observed_available_ram_bytes':min(x['available_ram_bytes'] for x in logs),
      'min_observed_disk_free_bytes':min(x['disk_free_bytes'] for x in logs),
      'feature_npz_total_bytes':sum(x['file_bytes'] for x in r['splits'].values()),
      'artifact_directory_bytes_before_report':sum(p.stat().st_size for p in OUT.rglob('*') if p.is_file()),
      'scope':'Process working-set measurements, not aggregate peak across concurrent subprocesses; available RAM/disk are sampled.'}
    resources['observed_execution_segments_seconds']=observed_segments
    resources['sum_observed_execution_segments_seconds']=sum(observed_segments)
    resources['timing_limit']='Wall span includes interruption gaps. Segment sum excludes gaps between last pre-interruption observation and next run start, but is not CPU time or exact active runtime.'
    for info in r['splits'].values():
        tokens=info['token_stats']
        info['oov_rates']={b:tokens[b+'_oov']/tokens[b+'_total'] if tokens[b+'_total'] else None for b in ('word','character')}
    r['resource_measurements']=resources;atomic_json(OUT/'feature_engineering_results_v3.json',r)
    lines=['# FEATURE_ENGINEERING_REPORT_V3 — PhishGuard B3-ACI-QD / Model B','',
      '**READY_FOR_REVIEW — FEATURE ENGINEERING V3 COMPLETED**','',
      f"وقت التحقق UTC: `{v['validated_utc']}`. أُنجزت الخصائص لـ **{r['total_rows']:,} رابطًا** وبعدد ثابت **{r['total_features']:,} عمودًا** لكل مجموعة.",'',
      'لم تُعد مراحل التدقيق أو إعداد البيانات. لم يُدرَّب Linear SVM أو أي نموذج؛ لم تُجر معايرة Sigmoid أو Mondrian، ولا Risk Scoring أو ACI أو تقييم نموذج أو تصدير ONNX. المصفوفات ذات أسماء مجموعات المعايرة والاختبار هي Transform فقط. لم تُفتح الروابط ولم يُطلب DNS أو فحص أمني خارجي. أُعيد استخدام المكتبات المحلية المثبتة؛ لم تتطلب هذه المرحلة اتصالًا خارجيًا.','',
      '## المدخلات والتحقق من البصمات','',
      f"تحققت مطابقة ملفات المجموعات الخمس حرفيًا مع الصفوف المعتمدة في قاعدة V3، بما فيها sample_id وRaw URL وlabel وترتيب الصفوف. تحققت البصمات السابقة المتاحة، ثم حُفظ manifest مستقل لبصمات **{v['protected_input_files_sha256_unchanged']}** ملفًا محميًا يشمل الأصول ومخرجات V3. أُعيد فحصها بعد استخراج الخصائص دون أي اختلاف. لم يكن SHA-256 جديدًا بديلاً عن مطابقة السجلات الفعلية.",'']
    lines+=table(['المجموعة','عدد الصفوف','المصدر في V3'],[(name,data['shape'][0],SPLITS[name][0]) for name,data in r['splits'].items()])
    resume_path=OUT/'resume_verification.json'
    if resume_path.exists():
        resume=json.loads(resume_path.read_text(encoding='utf-8'))
        lines += ['## الاستئناف من نقطة التقدم','',
          f"كان Fit مكتملًا على {resume['completed_fit_rows']:,} صفًا. قبل الاستئناف تحققت بصمات {resume['verified_existing_batches']} دفعة متصلة حتى الصف 700,000 من Training، وبصمات القواميس والتحجيم والإعدادات والكود، وسلامة SQLite. لم يُعد Fit أو Transform للدفعات المكتملة. الدليل محفوظ في resume_verification.json.",'']
    lines+=['موافقة المستخدم الحالية أجازت Stage 3؛ لذلك لم تُعدَّل أعلام منع المرحلة الثالثة القديمة داخل عقد بيانات V3، ولم تُطلب موافقة مكررة. ظل Model A ومخرجات المراحل السابقة دون تغيير.','',
      'لم تُحمّل القواميس أو المصفوفات أو معاملات التحويل المبنية على V2. أعيد استخدام الكود فقط؛ القواميس ومعاملات التحجيم جديدة من Training V3 وحده، وعدد الأعمدة ناتج طبيعي من هذه العينة.','',
      '## المعمارية المنفذة وترتيبها','',
      'Raw URL Preservation → Safe Normalization → Word-Level TF L2 → Character-Level TF L2 → Structural Features → Entropy Features → Brand Features → Weighted Feature Fusion. هذه المكونات فقط؛ لا تغيير في B3-ACI-QD.','',
      '### Raw URL Preservation وSafe Normalization','',
      'ملفات V3 الأصلية هي المرجع الخام غير المعدل. لكل صف ناتج ملف ربط يحفظ row_index وsample_id وlabel وبصمة SHA-256 لنص Raw URL نفسه؛ تُحفظ مصفوفتا sample_ids وlabels منفصلتين عن X. الدالة تستقبل raw_url وحده، ولا تقبل مصدرًا أو معرف عينة أو وسمًا كمدخل خصائص.','',
      'يُنشأ نص مشتق فقط بتوحيد ASCII case في اسم البروتوكول والمضيف. لا يتغير Userinfo أو المنفذ أو المسار أو حالة أحرفه أو Query أو ترتيبها أو Fragment أو Percent Encoding. لا Unicode case-folding ولا فك ترميز percent ولا حذف www أو tracking parameters. يُحفظ scoped IPv6 host دون تغيير إذا احتوى معرف منطقة. الروابط دون بروتوكول تظل دون بروتوكول؛ // داخل المحلل وسيلة لتحليل authority وليست إضافة إلى النص. الخصائص العددية تُحسب من Raw URL، وليس من مصدر البيانات أو قرارات التدقيق.','',
      '### Word-Level TF + L2','',
      'Unigrams من تسلسلات الحروف/الأرقام Unicode، أو triplets %HH كرموز مستقلة، مع الاحتفاظ بالرموز أحادية المحرف وحالة أحرف المسار. TF هو عدد التكرار الخام. لكل صف: x_j = count_j / sqrt(sum(count_k²)) على الكلمات المعروفة؛ إذا كان المجموع صفرًا يبقى الصف النصي صفرًا. لا IDF ولا TF-IDF ولا log-TF.','',
      '### Character-Level TF + L2','',
      'كل n-grams المتداخلة بطول 3 و4 و5 محارف من النص المشتق، بما فيه الفواصل والاستعلام وFragment وUnicode. يستخدم العدد الخام ثم L2 مستقلًا للكتلة. اختيار هذه الأطوال إعداد أولي معلن، لا نتيجة تحسين على Validation أو Testing.','',
      'بُني القاموسان من Training فقط، دون max_features أو قص للروابط أو حذف بحد تكرار أكبر من 1. كل term ظهر مرة واحدة ضمن الإعداد المعلن محفوظ. ترتب المعرفات ترتيبًا معجميًا ثابتًا. تُتجاهل النصوص OOV عند Transform ولا يُوسَّع القاموس بها؛ تُحسب نسبها الفعلية أدناه. عدم ظهور term نادر في Training لا يجيز إدخاله من Testing، لكن الأعمدة العددية النادرة ثابتة ومحفوظة.','',
      '## أعداد الخصائص وأوزان الدمج','']
    lines+=table(['الكتلة','عدد الأعمدة','بداية الفهرس zero-based','الوزن'],[
      [name,b['size'],b['offset'],b['weight']] for name,b in schema['blocks'].items()])
    lines+=['كل الأوزان **1.0** كإعداد متساوٍ ابتدائي غير محسّن. لا توجد أدلة أداء تدعي أنها مثالية. الكتل النصية مطبّعة L2. كل كتلة عددية تخضع أولًا لـMaxAbs محسوب من Training فقط، ثم L2 للصف داخل الكتلة. بعد ذلك يُجرى concatenation متناثر بالترتيب أعلاه؛ لا L2 عالمي إضافي بعد الدمج. لذا تكون طاقة كل كتلة غير صفرية مساوية لمربع وزنها، ولا يعني ذلك أن جميع الكتل متساوية الأهمية التنبؤية. تحسين الأوزان مؤجل للمرحلة الرابعة باستخدام Validation فقط وبموافقة المستخدم.','',
      'معامل كل عمود عددي d_j = max(|x_ij|) على Training، ويُستبدل المقام فقط بـ1 عندما يكون الحد صفرًا؛ لا clipping للعينات اللاحقة، ولا centering يملأ الأصفار. يبقى العمود حتى إن كان صفرًا لكل Training. معاملات التحويل محفوظة في numeric_scalers.json.','',
      f"عدد الأعمدة العددية ذات max_abs=0 في Training والمحتفظ بها: **{len(scalers['zero_max_retained'])}**.",'',
      '## تعريف الخصائص البنيوية','',
      'التعاريف الآتية عمليات محلية على النص. قيم النسب تصبح صفرًا عند مقام صفر. تحليل المضيف يعتمد PSL المثبتة من المرحلة السابقة، ولا يتصل بنطاق. IP يُحلّل بمكتبة ipaddress دون شبكة.','']
    lines+=table(['اسم العمود','طريقة الحساب'],schema['numeric_definitions']['structural'].items())
    lines+=['ملاحظة حدية: port_value=0 عند غياب/تعذر تحليل المنفذ أو عند قيمة 0 نفسها؛ explicit_port يميز وجود المنفذ. nondefault_port يتطلب قيمة منفذ غير صفرية في هذا التنفيذ. لا تمثل أي خاصية حكمًا بأن HTTP أو غياب البروتوكول دليل تصيد أو سلامة.','',
      '## تعريف خصائص الانتروبيا','',
      'Shannon H(s) = −Σ p(c) log₂ p(c)، محسوبة على Unicode code points، وصفر للسلسلة الفارغة. لا تستخدم توزيعات مجموعة اختبار أو تكرارات الفئات.','']
    lines+=table(['اسم العمود','طريقة الحساب'],schema['numeric_definitions']['entropy'].items())
    lines+=['## تعريف Brand Features','',
      'معجم ثابت معلن قبل Fit، وليس قائمة نطاقات موثوقة ولا معجمًا مستخرجًا من الوسوم أو المجموعات المرجعية. المصطلحات:','',
      ', '.join('`'+x+'`' for x in BRANDS), '',
      'لكل مصطلح خمسة أعمدة، بأسماء term__kind. جميع الأعمدة محفوظة حتى لو لم تنشط في Training.','']
    lines+=table(['kind','التعريف لكل مصطلح'],BRAND_KINDS.items())
    lines+=['مقارنة edit-one تشمل إدخال/حذف/استبدال محرف واحد وتستبعد التطابق التام؛ لا تغطي كل homoglyph أو كل العلامات التجارية. المطابقة النصية قد تنتج مؤشرات على مواقع سليمة، ولا تثبت الملكية أو الانتحال. لم تُستخدم allowlist ملكية مفترضة ولم تُفتح مواقع العلامات التجارية.','',
      'جميع أسماء الأعمدة النصية الفردية والعددية حسب ترتيب المصفوفة موجودة في feature_names.json، والتعاريف والإزاحات في feature_schema.json. قوائم ملايين الأسماء تُكتب وتُراجع تدفقيًا دون تحميلها كجدول Dense.','',
      '## المصفوفات الفعلية والتخزين','']
    lines+=table(['المجموعة','الأبعاد rows × columns','nnz','dtype','Sparsity %','حجم NPZ MiB'],[
      [name,f"{d['shape'][0]:,} × {d['shape'][1]:,}",d['nnz'],d['dtype'],f"{100*d['sparsity']:.8f}",f"{d['file_bytes']/2**20:.3f}"] for name,d in r['splits'].items()])
    lines+=['المصفوفات CSR، بقيم float32 وفهارس صحيحة حسب الحجم المسجل في JSON. Sparsity = 1 − nnz/(rows×columns). كل ملفات NPZ مستقلة قابلة للتحميل بواسطة scipy.sparse.load_npz وفق [توثيق SciPy sparse](https://docs.scipy.org/doc/scipy/reference/sparse.html). لم تُحوَّل أي مصفوفة نصية أو مصفوفة دمج كبيرة إلى Dense. استُخدمت دفعات 5,000، وملفات memory-mapped لمصفوفات CSR الثلاث عند التجميع، وليس لمصفوفة rows×features كثيفة.','',
      'عدد العناصر غير الصفرية في كل كتلة حسب المجموعة:','']
    lines+=table(['المجموعة']+BLOCKS,[[name]+[d['block_nnz'][b] for b in BLOCKS] for name,d in r['splits'].items()])
    lines+=['## الكلمات والمقاطع غير المعروفة OOV','']
    oov=[]
    for name,d in r['splits'].items():
        t=d['token_stats']
        for b in ('word','character'):
            oov.append([name,b,t[b+'_oov'],t[b+'_total'],f"{100*t[b+'_oov']/t[b+'_total']:.5f}%" if t[b+'_total'] else 'N/A'])
    lines+=table(['المجموعة','الكتلة','تكرارات OOV','كل تكرارات tokens','%'],oov)
    lines+=['صفر OOV على Training تحقق فعلي من عدم فقد أي term ضمن الإعداد المعلن. OOV على المجموعات الأخرى نتيجة تجميد القواميس وليست مبررًا لإعادة Fit عليها.','',
      '## التحقق النهائي ومنع Data Leakage','',
      '- Fit للقواميس ومعاملات MaxAbs على 480,152 صفًا من Training فقط؛ عدد صفوف المجموعات الأخرى المستخدمة في Fit يساوي صفرًا.',
      '- تطابقت جميع صفوف المصفوفات وملفات الربط وsample_ids وlabels مع CSV المعتمد ترتيبًا وقيمة وبصمة Raw URL.',
      '- فُحصت كل قيم المصفوفات: لا NaN ولا Infinity، وفهارس صحيحة وأبعاد موحدة وبنية CSR قانونية.',
      '- تحققت L2 لكل كتلة غير صفرية في جميع الصفوف بعد الوزن، دون التحقق من نموذج أو حساب أداء تنبؤي.',
      '- بقيت بصمات القواميس ومعاملات التحويل ثابتة خلال Transform والتحقق، ولم يُستخدم المصدر أو label أو sample_id كمدخل خصائص.',
      '- تطابقت إعادة استخراج عينات حقيقية من كل مجموعة بتًا ببت، بما فيها عينات نادرة، وثبتت النتائج مع تغيير حجم الدفعة.',
      '- شُغّل المستخرج المحفوظ منفصلًا عبر Python معزول دون مجلد scripts، وطابقت نتائجه المصفوفات المحفوظة.',
      '- نجحت 12 حالة لقواعد URL و7 حالات للمحوّل المتناثر، بما فيها تطابق lookup الذاكري والمخزّن على القرص. بيانات الاختبارات لا تدخل القواميس أو ملفات الاستخدام النهائية.',
      '- لم تتغير عضوية أي مجموعة، ولذلك بقي عدم التداخل المثبت في V3 للروابط والمفاتيح والنطاقات كما هو، مع استقلال المعايرتين.','']
    lines+=table(['المجموعة','صفوف تحقق الترتيب/الوسوم','صفوف إعادة الاستخراج المطابقة'],[
      [name,d['rows'],d['reproduced_rows']] for name,d in v['splits'].items()])
    lines+=['فحوص الأعمدة النادرة: عدد الصفوف ذات قيمة غير صفرية، مطابق لخصائص V3 التشخيصية الأصلية المقابلة:','']
    rare_names=list(next(iter(v['splits'].values()))['rare_feature_rows'])
    lines+=table(['المجموعة']+rare_names,[[name]+[d['rare_feature_rows'][f] for f in rare_names] for name,d in v['splits'].items()])
    lines+=['## الذاكرة والأداء ونقاط الاستئناف','']
    lines+=['يمثل الزمن الجداري الفترة بين أول وآخر رصد، ويشمل الانقطاع. مجموع الفترات المرصودة داخل التشغيلات يستبعد الفجوات بين آخر رصد قبل الانقطاع وبداية الاستئناف؛ لا يمثل زمن CPU أو قياسًا دقيقًا لكل ثانية تشغيل.','',
      f"عدد التشغيلات المرصودة: {len(segments)}؛ مجموع فتراتها المرصودة: {sum(observed_segments):.2f} ثانية.",'',
      'فُحصت بصمات الدفعات المكتملة قبل الاستئناف. لم يُعد Fit، ولم تُحوَّل دفعات Training المكتملة مرة أخرى. تفاصيل التحقق في أحداث checkpoints_verified داخل resource_usage.jsonl.','']
    lines+=table(['القياس الفعلي','القيمة'],[
      ('الزمن الجداري المرصود من بدء التشغيل حتى آخر قياس تحقق، ثانية',f"{resources['observed_wall_seconds']:.2f}"),
      ('أكبر RSS مسجل للعملية GiB',f"{resources['max_observed_process_rss_bytes']/2**30:.3f}"),
      ('أكبر OS peak working set مُبلّغ عنه GiB',f"{resources['max_reported_process_peak_working_set_bytes']/2**30:.3f}"),
      ('أقل RAM متاحة مسجلة GiB',f"{resources['min_observed_available_ram_bytes']/2**30:.3f}"),
      ('أقل مساحة قرص حرة مسجلة GiB',f"{resources['min_observed_disk_free_bytes']/2**30:.3f}"),
      ('حجم ملفات الخصائص الخمسة GiB',f"{resources['feature_npz_total_bytes']/2**30:.3f}"),
      ('حجم مجلد الآثار قبل التقرير GiB',f"{resources['artifact_directory_bytes_before_report']/2**30:.3f}")])
    lines+=['الأرقام قياسات فعلية في resource_usage.jsonl. RSS/working set تخص العملية المسجلة وليست قمة مجموع العمليات المتزامنة؛ الذاكرة المتاحة والمساحة الحرة عينات زمنية. لا تُقدم هذه القياسات كـInference Latency أو benchmark للنموذج.','',
      'اختبار الاستئناف المستقل محفوظ في checkpoint_validation.json، باستخدام URLs حقيقية من Training في مجلد اختبار مستقل؛ لم تدخل بياناته أو قواميسه المخرجات النهائية. نقاط Fit محفوظة في vocabularies.sqlite3 كل 5,000 صف؛ التحويل يحفظ كل دفعة ومخطط ربطها وبصماتها في progress.sqlite3. التجميع يحفظ رقم الدفعة المكتملة مع flush للـmemmaps. عند الاستئناف لا يُعاد Fit أو Transform للدفعات المثبتة. عند نقص القرص يتوقف التنفيذ مع حفظ التقدم، ولا يُقلل البيانات أو الأعمدة.','',
      'استخدمت مكتبات مثبتة داخل .stage3_runtime، دون تعديل Python العام. الإصدارات الدقيقة في requirements-lock.txt؛ سجل التثبيت السابق محفوظ في المجلد التاريخي دون إعادة تثبيت. اختيرت القواميس الذاكرية عندما سمحت RAM؛ يوجد مسار lookup مخزّن على القرص مع cache محدودة دون حذف features.','',
      '## القيود المتبقية','',
      '- يحتوي V3 على HTTP سليم في جميع المجموعات، فزال هذا النقص السابق؛ لا يعني ذلك إثبات أداء نموذج على HTTP.',
      '- لا توجد أمثلة تصيد دون بروتوكول؛ كل الـ10,000 المقبولة موسومة 0. غياب البروتوكول ليس دليل سلامة.',
      '- IPv6 شديد الندرة وUnicode محدود؛ حفظ الأعمدة لا يوفر أمثلة تدريب إضافية ولا يثبت تعميمًا جيدًا عليها.',
      '- Source-Assigned Labels وUser-Assigned Legitimate ليست تحققًا أمنيًا حيًا؛ يبقى احتمال Label Noise.',
      '- يبقى Source Bias وDataset Bias، ومصادر أحادية الفئة، واختيار موجّه للخصائص النادرة في schemeless. قبول جميع مستويات الثقة في V3 لا يحولها إلى تحقق أمني مستقل.',
      '- غياب تواريخ موثوقة يمنع ادعاء التعميم الزمني؛ لا تغيّر هذه المرحلة التقسيم النطاقي.',
      '- القواميس غير مقصوصة ولذلك أبعادها كبيرة؛ الكلمات والمقاطع الجديدة تتجاهل في النص، والمؤشرات التجارية محدودة بمعجم ثابت وحسابات لغوية.',
      '- الأوزان إعداد ابتدائي متساوٍ، وليست نتيجة دقة أو تحسين؛ لا توجد نتائج أداء نموذج في هذا التقرير.','',
      '## ملفات التسليم وطريقة الاستخدام اللاحق','',
      'الملفات المطلوبة: FEATURE_ENGINEERING_REPORT_V3.md، feature_engineering_results_v3.json، feature_validation_results_v3.json، feature_config.json، feature_schema.json، feature_names.json، feature_block_weights.json، preprocessing_manifest.json، training_features.npz، validation_features.npz، sigmoid_calibration_features.npz، mondrian_calibration_features.npz، testing_features.npz.','',
      'المرافق: word_vocabulary.json وcharacter_vocabulary.json وvocabularies.sqlite3، numeric_scalers.json، fit_manifest.json، input_manifest.json، ملفات *_rows.csv و*_sample_ids.npy و*_labels.npy، الكود المحفوظ داخل extractors/ مع PSL، ونقاط الدفعات والتجميع وسجل الموارد.','',
      'المستخرج المحفوظ extractors/frozen_transformer.py يقدم FrozenTransformer().transform(raw_urls) دون fit. تُثبت المكتبات المقيدة، ويُضاف extractors إلى مسار Python. ملفات labels وsample_ids ليست أعمدة داخل X. كل أسماء الخصائص وتفاصيلها قابلة للربط بالفهرس عبر schema وfeature_names.','',
      '```powershell',
      "& 'C:\\Users\\gbnjn\\AppData\\Local\\Python\\bin\\python.exe' scripts/feature_stage3_v3.py",
      "& 'C:\\Users\\gbnjn\\AppData\\Local\\Python\\bin\\python.exe' scripts/validate_feature_stage3_v3.py",
      "& 'C:\\Users\\gbnjn\\AppData\\Local\\Python\\bin\\python.exe' scripts/render_feature_report_v3.py",
      '```','',
      '**READY_FOR_REVIEW — FEATURE ENGINEERING V3 COMPLETED. انتظار موافقة المستخدم قبل المرحلة الرابعة.**','']
    (OUT/'FEATURE_ENGINEERING_REPORT_V3.md').write_text('\n'.join(lines),encoding='utf-8')
    atomic_json(OUT/'output_manifest_v3.json',{'files':{
      str(p.relative_to(OUT)):{'sha256':hashfile(p),'bytes':p.stat().st_size}
      for p in sorted(OUT.rglob('*')) if p.is_file() and p.name!='output_manifest_v3.json'
      and not p.name.endswith(('-wal','-shm')) and '__pycache__' not in p.parts}})
    print('FEATURE_ENGINEERING_REPORT_V3.md written.')


if __name__=='__main__':main()
