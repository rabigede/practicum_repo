from streamlit.testing.v1 import AppTest
app = AppTest.from_file("ml/streamlit/app.py",default_timeout=90).run()
for mode in ["Классификация","Регрессия"]:
    app.radio[0].set_value(mode).run()
    app.button[0].click().run()
    assert not app.exception and not app.error and app.metric, (app.exception,app.error)
    print([x.value for x in app.metric])
    app.checkbox[0].check().run()
    assert not app.exception
    app.slider[0].set_value(25).run()
    assert not app.metric
    app.slider[0].set_value(20).run()
