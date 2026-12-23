from pashto_norm import is_clean, normalize, number_to_words

# variants
assert normalize("كور") == "کور"
assert normalize("گل") == "ګل"
assert normalize("سړے") == "سړی"
assert normalize("پیسې") == "پيسې"           # medial yeh unified
assert normalize("سړی") != normalize("سړي")  # final forms stay distinct
assert normalize("نجلۍ") == "نجلۍ"
assert normalize("کـــور") == "کور" and normalize("کُور") == "کور"
assert normalize("ح\u0654ای") == "ځای"
assert normalize("ه\u0654") == "ۀ" and normalize("ۂ") == "ۀ"
assert normalize("۲۵") == "پنځه ويشت" == normalize("25") == normalize("٢٥")
assert normalize("2026") == "دوه زره او شپږ ويشت"
assert normalize("1,000") == "زر"
assert normalize("50%") == "پنځوس سلنه"
assert normalize("3.5") == "درې اعشاريه پنځه"
assert normalize("0300") == "صفر درې صفر صفر"
assert normalize("سلام, څنګه يې?", "tts") == "سلام، څنګه يې؟"
assert normalize("سلام، څنګه يې؟") == "سلام څنګه يې"

# full Pashto alphabet, Urdu keyboard fixes, and all 5 final ye forms
assert normalize("ځان څنګه ښه ږغ پاڼه ګل کتاب ټول ډوډۍ ړند") == "ځان څنګه ښه ږغ پاڼه ګل کتاب ټول ډوډۍ ړند"
assert normalize("ٹول ڈوڈۍ ڑند") == "ټول ډوډۍ ړند"
assert normalize("ہ ھ ە") == "ه ه ه"
assert normalize("ى") == "ی"
assert len({normalize(w) for w in ["سړی", "سړي", "سړې", "سړۍ", "سړئ"]}) == 5
assert not is_clean(normalize("پاںه"))  # Urdu noon ghunna rejected during training

# every number word must survive normalization and pass the filter
for n in list(range(0, 1200)) + [2000, 100000, 1000000, 2500000, 10**9 + 5]:
    w = number_to_words(n)
    assert normalize(w) == w and is_clean(w), (n, w, normalize(w))

# idempotence
for s in ["سړے گل کُور ۲۰۲۶ 50% پیسې", "hello کور"]:
    assert normalize(normalize(s)) == normalize(s)
assert not is_clean(normalize("hello کور"))
print("all tests passed")