import re
import numpy as np
import pandas as pd
import streamlit as st
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import roc_auc_score

st.set_page_config(page_title="Retention Radar", page_icon="📡", layout="wide")

@st.cache_data
def make_data(n=900, seed=42):
    rng = np.random.default_rng(seed)
    rows=[]
    for i in range(n):
        login_days=int(rng.integers(0,31))
        usage=int(rng.integers(5,181))
        tickets=int(rng.poisson(2))
        unresolved=int(min(tickets, rng.binomial(tickets, .35)))
        sentiment=float(np.clip(rng.normal(.15 - unresolved*.18, .55), -1, 1))
        tenure=int(rng.integers(1,37))
        failed_payments=int(rng.binomial(3, .08))
        score=(-2.1 + .09*login_days - .008*usage + .55*unresolved - .9*sentiment
               + .03*failed_payments - .025*tenure)
        p=1/(1+np.exp(-score))
        churn=int(rng.random()<p)
        rows.append([f"CUST-{1000+i}",login_days,usage,tickets,unresolved,sentiment,tenure,failed_payments,churn])
    return pd.DataFrame(rows,columns=["customer_id","login_days_30d","usage_minutes_30d","support_tickets","unresolved_tickets","sentiment","tenure_months","failed_payments","churned"])

df=make_data()
features=["login_days_30d","usage_minutes_30d","support_tickets","unresolved_tickets","sentiment","tenure_months","failed_payments"]
X_train,X_test,y_train,y_test=train_test_split(df[features],df.churned,test_size=.25,random_state=42,stratify=df.churned)
model=RandomForestClassifier(n_estimators=250,max_depth=7,min_samples_leaf=5,random_state=42,class_weight="balanced")
model.fit(X_train,y_train)
df["risk"]=model.predict_proba(df[features])[:,1]
auc=roc_auc_score(y_test,model.predict_proba(X_test)[:,1])

st.title("📡 Retention Radar")
st.caption("AI-assisted customer retention: signal → risk → explanation → action → outcome")

c1,c2,c3=st.columns(3)
c1.metric("Customers monitored",len(df))
c2.metric("High-risk accounts",int((df.risk>=.70).sum()))
c3.metric("Model ROC-AUC",f"{auc:.2f}")

st.subheader("Priority queue")
view=df.sort_values("risk",ascending=False).head(25).copy()
view["risk"]=view["risk"].map(lambda x:f"{x:.0%}")
view["sentiment"]=view["sentiment"].map(lambda x:f"{x:.2f}")
st.dataframe(view[["customer_id","risk","login_days_30d","usage_minutes_30d","unresolved_tickets","sentiment","tenure_months"]],use_container_width=True,hide_index=True)

st.subheader("Conversation intelligence")
message=st.text_area("Paste a customer message", "We've had several issues this month and nobody has resolved them. Our team barely logs in anymore. If this continues, we'll probably cancel.",height=120)

def analyze(text):
    t=text.lower()
    cancel=any(x in t for x in ["cancel","cancellation","churn","leave","switch","terminate"])
    urgency=any(x in t for x in ["urgent","asap","immediately","today","frustrated","unacceptable"])
    support=any(x in t for x in ["support","ticket","resolved","issue","problem","bug"])
    adoption=any(x in t for x in ["barely log","not using","low usage","inactive","team doesn't use"])
    neg=sum(t.count(x) for x in ["bad","poor","frustrated","issue","problem","broken","unacceptable","disappointed"])
    pos=sum(t.count(x) for x in ["great","happy","love","good","excellent"])
    sentiment="Negative" if neg>pos else "Positive" if pos>neg else "Neutral"
    return sentiment,cancel,urgency,support,adoption

sent,cancel,urgent,support,adoption=analyze(message)
tags=[]
if cancel: tags.append("Cancellation intent")
if urgent: tags.append("Urgency")
if support: tags.append("Support friction")
if adoption: tags.append("Low adoption")
if not tags: tags.append("General feedback")

a,b=st.columns(2)
a.write("**Detected sentiment:**",sent)
a.write("**Risk themes:** "+", ".join(tags))
action="Escalate to a human and schedule a recovery call" if cancel or urgent else "Send targeted follow-up and monitor usage"
b.info("**Recommended next action**\n\n"+action)

st.subheader("Draft recovery message")
draft=f"""Hi — thanks for flagging this. I’m sorry the recent experience has been frustrating.

I’d like to understand the specific issues your team is facing and make sure we address the highest-impact problems first. Would you be open to a short call so we can review what happened and agree on the next steps?

Best,
Customer Success"""
st.text_area("Editable draft",draft,height=170)

st.caption("Portfolio prototype using synthetic data. Human review is required before any real customer action.")
