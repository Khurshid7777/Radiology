"""The D208 bot texts (RU / UZ). The older texts live in ``ecgscan.i18n``."""

from __future__ import annotations

_T = {
    "need_code": (("Доступ к боту — по коду приглашения. Отправьте: /code ВАШКОД\n"
                  "Код выдаёт администратор CardioVision. Ваш Telegram id: {user_id}"),
                  ("Botdan foydalanish — taklif kodi bilan. Yuboring: /code KODINGIZ\n"
                  "Kodni CardioVision administratori beradi. Telegram id: {user_id}")),
    "code_ok": ("Код принят — можно присылать ЭКГ файлом (фото, PDF, файл аппарата).",
                "Kod qabul qilindi — EKGni fayl sifatida yuborishingiz mumkin."),
    "code_bad": ("Код не подходит или отозван. Проверьте код у администратора.",
                 "Kod mos emas yoki bekor qilingan. Administrator bilan tekshiring."),
    "group": ("Бот работает только в личном чате: в группе ответ увидят все участники.",
              "Bot faqat shaxsiy chatda ishlaydi."),
    "probe": (("Замер камеры: откройте страницу кнопкой ниже, наведите телефон на любой лист (пациент не нужен), "
               "пройдите шаги 1–3 и пришлите скопированный отчёт. Страница ничего не отправляет: в отчёте только числа."),
              ("Kamera o'lchovi: quyidagi tugma bilan sahifani oching, telefonni istalgan varaqqa qarating (bemor kerak "
               "emas), 1–3 qadamlarni bajaring va nusxalangan hisobotni yuboring. Sahifa hech narsa yubormaydi: "
               "hisobotda faqat raqamlar.")),
    "probe_btn": ("Открыть замер камеры", "Kamera o'lchovini ochish"),
    "probe_off": ("Страница замера не настроена: у бота нет публичного адреса сайта.",
                  "O'lchov sahifasi sozlanmagan: botda saytning ochiq manzili yo'q."),
    "app": (("CardioVision внутри Telegram: откройте кнопкой ниже или кнопкой меню слева от поля ввода. "
             "Вход — по ключу клиники, как на сайте."),
            ("CardioVision Telegram ichida: quyidagi tugma yoki kiritish maydonining chap tomonidagi menyu tugmasi bilan "
             "oching. Kirish — klinika kaliti bilan, saytdagidek.")),
    "app_btn": ("Открыть CardioVision", "CardioVision'ni ochish"),
    "app_off": ("Сайт в Telegram не настроен: у бота нет публичного адреса сайта.",
                "Telegramdagi sayt sozlanmagan: botda saytning ochiq manzili yo'q."),
    "cmd_scan": ("Снять ЭКГ в полном качестве", "EKGni to‘liq sifatda suratga olish"),
    "cmd_app": ("Открыть CardioVision", "CardioVision'ni ochish"),
    "cmd_probe": ("Замер камеры телефона", "Telefon kamerasini o‘lchash"),
    "agent_key": (("Ключ для программы на ноутбуке (действует {days} дн.). Скопируйте строку ниже целиком и вставьте в "
                   "программу при настройке — больше ничего вводить не нужно:\n\n<code>{agent_key}</code>\n\n"
                   "Записи с аппарата будут приходить сюда. Отключить: /agent off. Никому не пересылайте этот ключ."),
                  ("Noutbukdagi dastur uchun kalit ({days} kun amal qiladi). Quyidagi qatorni to‘liq nusxalab, sozlashda "
                   "dasturga qo‘ying — boshqa hech narsa kiritish shart emas:\n\n<code>{agent_key}</code>\n\n"
                   "Apparatdagi yozuvlar shu yerga keladi. O‘chirish: /agent off. Bu kalitni hech kimga yubormang.")),
    "agent_off": ("Программы на ноутбуке отключены: {n}. Записи от них больше не принимаются.",
                  "Noutbukdagi dasturlar o‘chirildi: {n}. Ulardan yozuvlar endi qabul qilinmaydi."),
    "agent_none": ("Нет подключённых программ.", "Ulangan dasturlar yo‘q."),
    "agent_got": ("Получена запись с аппарата (через программу на ноутбуке).",
                  "Apparatdan yozuv olindi (noutbukdagi dastur orqali)."),
    "agent_later": ("Запись с аппарата отложена: сначала разберу это фото, потом вернусь к ней.",
                    "Apparatdan kelgan yozuv keyinga qoldirildi: avval shu rasmni ko‘rib chiqaman, keyin unga qaytaman."),
    "agent_dropped": ("Запись с аппарата не принята: очередь заполнена (мест: {n}). Отправьте её с ноутбука ещё раз позже.",
                      "Apparatdan kelgan yozuv qabul qilinmadi: {n} ta yozuv navbatda. Uni noutbukdan keyinroq qayta yuboring."),
    "agent_unset": ("Программа на ноутбуке не настроена: у бота нет ключа для сервера.",
                    "Noutbukdagi dastur sozlanmagan: botda server kaliti yo‘q."),
    "admin_only": ("Команда только для администратора.", "Faqat administrator uchun."),
    "invite": ("Новый код: {code} (метка: {label})\nСсылка для входа: {link}\nОтозвать: /revoke {code}",
               "Yangi kod: {code} ({label})\nKirish havolasi: {link}\nBekor qilish: /revoke {code}"),
    "codes_none": ("Кодов пока нет. Новый: /invite метка", "Kodlar yo'q. Yangi: /invite belgi"),
    "revoked": ("Код {code} отозван: вошедшие по нему больше не могут присылать ЭКГ.",
                "{code} kodi bekor qilindi."),
    "revoke_unknown": ("Такого кода нет.", "Bunday kod yo'q."),
    "actions": ("Что ещё сделать с этим анализом:", "Bu tahlil bilan yana nima qilish mumkin:"),
    "btn_symptoms": ("Указать симптомы", "Belgilarni ko'rsatish"),
    "btn_share": ("Ссылка для коллеги", "Hamkasb uchun havola"),
    "btn_lang": ("O'zbekcha", "Русский"),
    "btn_recalc_sym": ("Пересчитать с симптомами", "Belgilar bilan qayta hisoblash"),
    "symptoms_pick": ("Отметьте симптомы и когда они начались, затем «Пересчитать с симптомами».",
                      "Belgilarni va boshlanish vaqtini belgilang, so'ng «qayta hisoblash»."),
    "share": ("Ссылка для коллеги (PDF без фото, действует 7 дней):\n{url}",
              "Hamkasb uchun havola (rasmsiz PDF, 7 kun amal qiladi):\n{url}"),
    "share_fail": ("Ссылку сделать не удалось — анализ больше не хранится или сервер недоступен.",
                   "Havola yaratilmadi — tahlil saqlanmagan yoki server mavjud emas."),
    "ask_patient": (("Укажите пол и возраст пациента, например: «54 м», «ж 7», «3 мес м».\n"
                    "Если не знаете — нажмите «Пропустить» (тогда нормы взрослого)."),
                    ("Bemorning jinsi va yoshini yozing, masalan: «54 e», «a 7», «3 oy e».\n"
                    "Bilmasangiz — «O'tkazib yuborish» (unda kattalar me'yori).")),
    "ask_patient_again": ("Не понял ответ. Напишите, например, «54 м» или «ж 7», или нажмите «Пропустить».",
                          "Javobni tushunmadim. Masalan «54 e» yoki «a 7» yozing, yoki «O'tkazib yuborish»."),
    "ask_note": (("Есть ли диагноз или описание (заключение врача, аппарата, клиника)? Напишите текст "
                 "или нажмите «Нет». Не пишите ФИО пациента."),
                 ("Tashxis yoki tavsif bormi (shifokor, apparat xulosasi, klinika)? Matn yozing yoki «Yo'q» "
                 "tugmasini bosing. Bemor F.I.Sh.ni yozmang.")),
    "compressed": (("⚠️ Это сжатая копия: Telegram уменьшает фото, и мелкие зубцы теряются — заключение будет "
                    "ориентировочным. Для точного анализа пришлите оригинал файлом:\n"
                    "• Android: 📎 → «Файл» → «Галерея» → выберите снимок\n"
                    "• iPhone: 📎 → «Файл» → «Выбрать фото или видео» → выберите снимок\n"
                    "Сейчас разберу и эту копию."),
                   ("⚠️ Bu siqilgan nusxa: Telegram suratni kichraytiradi, mayda tishchalar yo'qoladi — xulosa "
                    "taxminiy bo'ladi. Aniq tahlil uchun asl nusxani fayl sifatida yuboring:\n"
                    "• Android: 📎 → «Fayl» → «Galereya» → suratni tanlang\n"
                    "• iPhone: 📎 → «Fayl» → «Rasm yoki video tanlash» → suratni tanlang\n"
                    "Hozir bu nusxani ham tahlil qilaman.")),
    "btn_skip": ("Пропустить", "O'tkazib yuborish"),
    "btn_no": ("Нет", "Yo'q"),
    "analysing": ("Анализирую…", "Tahlil qilinmoqda…"),
    "pending_expired": ("Вопросы устарели — пришлите ЭКГ ещё раз.", "Savollar eskirdi — EKGni qayta yuboring."),
    "group_added": (("Бот добавлен в группу «{title}». Читать из неё фото ЭКГ и присылать разбор "
                     "администраторам в личный чат? В самой группе бот ничего не пишет.\n\n"
                     "Чтобы бот видел фото, сделайте его администратором группы или отключите Privacy mode "
                     "в @BotFather (/setprivacy → Disable) и добавьте бота заново."),
                    ("Bot «{title}» guruhiga qo'shildi. Undagi EKG suratlarini o'qib, tahlilni administratorlarga "
                     "shaxsiy chatga yuboraymi? Guruhning o'zida bot hech narsa yozmaydi.\n\n"
                     "Bot suratlarni ko'rishi uchun uni guruh administratori qiling yoki @BotFather'da Privacy "
                     "mode'ni o'chiring (/setprivacy → Disable) va botni qayta qo'shing.")),
    "btn_group_on": ("Читать фото", "Suratlarni o'qish"),
    "btn_group_off": ("Не читать", "O'qimaslik"),
    "group_on": ("Группа «{title}»: чтение включено. Разбор каждой ЭКГ придёт сюда, в личный чат.",
                 "«{title}» guruhi: o'qish yoqildi. Har bir EKG tahlili shu yerga, shaxsiy chatga keladi."),
    "group_off": ("Группа «{title}»: чтение выключено.", "«{title}» guruhi: o'qish o'chirildi."),
    "groups_none": ("Групп пока нет. Добавьте бота в группу — сюда придёт сообщение с кнопкой.",
                    "Guruhlar yo'q. Botni guruhga qo'shing — bu yerga tugmali xabar keladi."),
    "groups_list": ("Группы (нажмите, чтобы включить или выключить чтение):",
                    "Guruhlar (o'qishni yoqish yoki o'chirish uchun bosing):"),
    "admins": ("Администраторы бота (Telegram id): {ids}\nРазборы из групп получают: {group_ids}",
               "Bot administratorlari (Telegram id): {ids}\nGuruh tahlillarini oladi: {group_ids}"),
    "btn_fb_ok": ("✅ Заключение верно", "✅ Xulosa to'g'ri"),
    "btn_fb_no": ("❌ Неверно", "❌ Noto'g'ri"),
    "btn_wpw_yes": ("WPW подтверждаю", "WPW tasdiqlayman"),
    "btn_wpw_no": ("WPW нет", "WPW yo'q"),
    "btn_wpw_missed": ("Здесь есть WPW", "Bu yerda WPW bor"),
    "btn_wpw_undo": ("Отменить ответ", "Javobni bekor qilish"),
    "wpw_kept_yes": ("Записано: WPW есть. Для обучения сохранён усреднённый комплекс ЭКГ, без снимка и ФИО, без срока удаления.",
                     "Yozildi: WPW bor. O'rgatish uchun o'rtacha EKG kompleksi muddatsiz saqlandi, surat va F.I.Sh. siz."),
    "wpw_kept_no": ("Записано: WPW нет. Для обучения сохранён усреднённый комплекс ЭКГ, без снимка и ФИО, без срока удаления.",
                    "Yozildi: WPW yo'q. O'rgatish uchun o'rtacha EKG kompleksi muddatsiz saqlandi, surat va F.I.Sh. siz."),
    "wpw_undone": ("Ответ про WPW отменён, пример удалён.", "WPW haqidagi javob bekor qilindi, namuna o'chirildi."),
    "wpw_child": ("Не записано: ответы про WPW для детских ЭКГ не сохраняются.",
                  "Yozilmadi: bolalar EKGsi uchun WPW javoblari saqlanmaydi."),
    "wpw_gone": ("Не записано: этот анализ больше не хранится на сервере.",
                 "Yozilmadi: bu tahlil serverda saqlanmayapti."),
    "wpw_unfit": ("Не записано: на этой ЭКГ не удалось выделить комплексы.",
                  "Yozilmadi: bu EKGda komplekslarni ajratib bo'lmadi."),
    "wpw_not_undone": ("Ответ про WPW не отменён: анализ уже удалён с сервера или сервер не ответил.",
                       "WPW haqidagi javob bekor qilinmadi: tahlil serverdan o'chirilgan yoki server javob bermadi."),
    "wpw_failed": ("Ответ про WPW не записан из-за сбоя на сервере. Попробуйте позже.",
                   "Serverdagi nosozlik sababli WPW javobi yozilmadi. Keyinroq urinib ko'ring."),
    "fb_ok": ("Записано: заключение верно. Спасибо!", "Yozildi: xulosa to'g'ri. Rahmat!"),
    "fb_no": (("Записано: заключение неверно. Что на самом деле? Напишите одним сообщением — диагноз "
               "или что не так (без ФИО пациента). Можно не отвечать."),
              ("Yozildi: xulosa noto'g'ri. Aslida nima? Bitta xabar bilan yozing — tashxis yoki nima "
               "noto'g'ri (bemor F.I.Sh.siz). Javob bermasangiz ham bo'ladi.")),
    "fb_comment": ("Записано, спасибо. Это попадёт в разбор ошибок.", "Yozildi, rahmat. Bu xatolar tahliliga kiradi."),
    "fb_gone": ("Оценку записать не удалось: анализ уже не хранится на сервере.",
                "Bahoni yozib bo'lmadi: tahlil serverda saqlanmayapti."),
    "rep_head": ("📊 CardioVision за {days} дн.: анализов — {n}", "📊 CardioVision {days} kun: tahlillar — {n}"),
    "rep_empty": ("За этот период ЭКГ не присылали.", "Bu davrda EKG yuborilmagan."),
    "rep_counts": ("Прочитано без пометки — {clean}, под пометкой «проверьте» — {gated}, не принято — {refused}.",
                   "Belgisiz o'qildi — {clean}, «tekshiring» belgisi bilan — {gated}, qabul qilinmadi — {refused}."),
    "rep_refused": ("Причины отказа:", "Rad etish sabablari:"),
    "rep_gates": ("Пометки:", "Belgilar:"),
    "rep_device": ("{what}: сверено с распечаткой аппарата {n}, совпало {agree}, показано с расхождением {silent}.",
                   "{what}: apparat chop etgani bilan solishtirildi {n}, mos {agree}, farq bilan ko'rsatildi {silent}."),
    "rep_feedback": ("Оценки врачей: {n}; верно — {agree}, неверно — {disagree}.",
                     "Shifokor baholari: {n}; to'g'ri — {agree}, noto'g'ri — {disagree}."),
    "rep_no_feedback": ("Оценок врачей за период нет — нажимайте «верно / неверно» под разбором.",
                        "Bu davrda shifokor baholari yo'q — tahlil ostida «to'g'ri / noto'g'ri»ni bosing."),
    "rep_fail": ("Сводку получить не удалось — сервер недоступен.", "Hisobotni olib bo'lmadi — server mavjud emas."),
    "group_head": ("📥 Из группы «{title}»", "📥 «{title}» guruhidan"),
    # D404: the paper speed and gain are confirmed by the user before a photo's result is shown.
    "scale_ask": (("Перед результатом проверьте скорость и усиление на ленте (аппарат печатает их внизу или вверху, "
                   "например «50 mm/sec 10 mm/mV»):\n{lines}\n{tail}\nЛента 12,5 мм/с не читается — распечатайте на 25 мм/с."),
                  ("Natijadan oldin lentadagi tezlik va kuchaytirishni tekshiring (apparat ularni pastda yoki tepada "
                   "bosadi, masalan «50 mm/sec 10 mm/mV»):\n{lines}\n{tail}\n12,5 mm/s tezlikdagi lenta o‘qilmaydi — 25 mm/s "
                   "tezlikda chop eting.")),
    # D418: the Uzbek of these three is not yet checked by a native speaker
    "speed_unsupported": (("Ленту со скоростью {v} мм/с программа не читает — только 25 и 50 мм/с. Распечатайте ЭКГ на 25 мм/с; "
                           "если аппарат не печатает из памяти, снимите новую ЭКГ на 25 мм/с."),
                          ("Dastur {v} mm/s tezlikdagi lentani o‘qimaydi — faqat 25 va 50 mm/s tezlikdagilarni. EKGni 25 mm/s "
                           "tezlikda chop eting; apparat xotiradan chop etmasa, 25 mm/s tezlikda yangi EKG oling.")),
    "speed_send_again": (("Если так напечатана только отдельная полоса ритма, а основная часть листа — 25 мм/с, пришлите снимок "
                          "ещё раз с подписью «25 мм/с»."),
                         ("Agar faqat alohida ritm lentasi shunday bosilgan bo‘lib, varaqning asosiy qismi 25 mm/s bo‘lsa, "
                          "suratni «25 mm/s» deb yozib qayta yuboring.")),
    "speed_answer_again": (("Если так напечатана только отдельная полоса ритма, а основная часть листа — 25 мм/с, ответьте на вопрос "
                            "ещё раз без этой скорости — снимок я сохранил."),
                           ("Agar faqat alohida ritm lentasi shunday bosilgan bo‘lib, varaqning asosiy qismi 25 mm/s bo‘lsa, "
                            "savolga bu tezliksiz qayta javob bering — surat saqlangan.")),
    "scale_speed_line": ("• скорость: {value}", "• tezlik: {value}"),
    "scale_gain_line": ("• усиление: {value}", "• kuchaytirish: {value}"),
    "scale_src_user": ("указано вами", "siz ko‘rsatgansiz"),
    "scale_src_print": ("напечатано на ленте", "lentada bosilgan"),
    "scale_src_pulse": ("по калибровочному импульсу", "kalibrovka impulsi bo‘yicha"),
    "scale_not_found": ("не найдено на снимке — выберите", "suratda topilmadi — tanlang"),
    "scale_tail_ok": ("Верно? Если нет — выберите значения кнопками.",
                      "To‘g‘rimi? Agar yo‘q bo‘lsa — tugmalar bilan tanlang."),
    "scale_tail_pick": ("Выберите значения кнопками, затем «Анализировать».",
                        "Qiymatlarni tugmalar bilan tanlang, so‘ng «Tahlil qilish»."),
    "btn_scale_ok": ("✅ Верно", "✅ To‘g‘ri"),
    "btn_scale_go": ("▶️ Анализировать", "▶️ Tahlil qilish"),
    "scale_pick_both": ("Выберите и скорость, и усиление.", "Tezlikni ham, kuchaytirishni ham tanlang."),
    # D406: whether the patient has a pacemaker — its spikes are not read on a photo.
    "scale_pace_line": ("• кардиостимулятор у пациента: по фото не определяется — выберите",
                        "• bemorda kardiostimulyator: fotodan aniqlanmaydi — tanlang"),
    "scale_tail_pace": ("Проверьте значения, отметьте, есть ли кардиостимулятор, и нажмите «Верно» или «Анализировать».",
                        ("Qiymatlarni tekshiring, kardiostimulyator bor-yo‘qligini belgilang va «To‘g‘ri» yoki "
                         "«Tahlil qilish» ni bosing.")),
    "btn_pace_no": ("ЭКС нет", "EKS yo‘q"),
    "btn_pace_yes": ("ЭКС есть", "EKS bor"),
    "scale_pick_all": ("Выберите скорость, усиление и есть ли кардиостимулятор.",
                       "Tezlik, kuchaytirish va kardiostimulyator bor-yo‘qligini tanlang."),
    "expired": ("Этот ответ устарел — пришлите ЭКГ ещё раз.", "Bu javob eskirgan — EKGni qayta yuboring."),
}

SYMPTOM_BTN = {"chest_pain": ("Боль в груди", "Ko'krakda og'riq"), "dyspnea": ("Одышка", "Hansirash"),
               "syncope": ("Обморок", "Hushdan ketish"), "palpitations": ("Сердцебиение", "Yurak urishi")}
ONSET_BTN = {"lt12h": ("< 12 ч", "< 12 soat"), "12to48h": ("12–48 ч", "12–48 soat"),
             "gt48h": ("> 48 ч", "> 48 soat"), "unknown": ("не знаю", "noma'lum")}


# SD-109: the report's names for the server's codes (RU, UZ); an unknown code is shown as it is.
REFUSAL_NAMES = {"low_resolution": ("мелкий снимок", "kichik surat"), "portrait": ("снимок на боку", "surat yonboshlagan"),
                 "strip_piece": ("кусок ленты", "lenta bo'lagi"), "too_large": ("слишком большой файл", "fayl juda katta"),
                 "no_ecg": ("ЭКГ не найдена", "EKG topilmadi"), "format": ("формат файла", "fayl formati"),
                 "other": ("другое", "boshqa")}
GATE_NAMES = {"photo_unreliable": ("чтение ненадёжно", "o'qish ishonchsiz"), "photo_coarse": ("грубый снимок", "qo'pol surat"),
              "no_ecg_signal": ("нет сигнала", "signal yo'q"), "amplitude_implausible": ("неправдоподобная амплитуда", "amplituda shubhali"),
              "poor_quality_signal": ("плохое качество", "sifat past"),
              "rhythm_unread": ("удары не распознаны", "zarbalar aniqlanmadi"), "limited_reading": ("прочитан только пульс", "faqat puls o'qildi"),
              "screen_photo_limited": ("фото экрана", "ekran surati")}
DEVICE_NAMES = {"hr_bpm": ("ЧСС", "YUCH"), "pr_ms": ("PR", "PR"), "qrs_ms": ("QRS", "QRS"), "qt_ms": ("QT", "QT")}


def tr(key: str, lang: str, **kw) -> str:
    ru, uz = _T[key]
    return (uz if lang == "uz" else ru).format(**kw)
