# pyright: ignore[reportMissingModuleSource]
import pandas as pd  # pyright: ignore[reportMissingImports, reportMissingModuleSource]
import numpy as np  # pyright: ignore[reportMissingImports, reportMissingModuleSource]
from sklearn.compose import ColumnTransformer  # pyright: ignore[reportMissingImports, reportMissingModuleSource]
from sklearn.impute import SimpleImputer  # pyright: ignore[reportMissingImports, reportMissingModuleSource]
from sklearn.pipeline import Pipeline  # pyright: ignore[reportMissingImports, reportMissingModuleSource]
from sklearn.preprocessing import OneHotEncoder, StandardScaler  # pyright: ignore[reportMissingImports, reportMissingModuleSource]
from sklearn.model_selection import train_test_split  # pyright: ignore[reportMissingImports, reportMissingModuleSource]
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score  # pyright: ignore[reportMissingImports, reportMissingModuleSource]
from sklearn.linear_model import LogisticRegression  # pyright: ignore[reportMissingImports, reportMissingModuleSource]
from sklearn.tree import DecisionTreeClassifier  # pyright: ignore[reportMissingImports, reportMissingModuleSource]
from sklearn.ensemble import RandomForestClassifier  # pyright: ignore[reportMissingImports, reportMissingModuleSource]
from sklearn.inspection import permutation_importance  # pyright: ignore[reportMissingImports, reportMissingModuleSource]

def train_and_evaluate(df, target, positive_value, protected="(none)"):
    data=df.drop_duplicates().dropna(subset=[target]).copy()
    y=(data[target].astype(str)==str(positive_value)).astype(int)
    if y.nunique()!=2: raise ValueError("Target must contain both positive and negative classes. Check positive class value.")
    protected_col=protected if protected!="(none)" and protected in data.columns else None
    X=data.drop(columns=[target]+([protected_col] if protected_col else []))
    if X.empty: raise ValueError("No predictor columns remain.")
    nums=X.select_dtypes(include="number").columns.tolist()
    cats=X.select_dtypes(exclude="number").columns.tolist()
    transformers=[]
    if nums: transformers.append(("num",Pipeline([("impute",SimpleImputer(strategy="median")),("scale",StandardScaler())]),nums))
    if cats: transformers.append(("cat",Pipeline([("impute",SimpleImputer(strategy="most_frequent")),("encode",OneHotEncoder(handle_unknown="ignore"))]),cats))
    prep=ColumnTransformer(transformers)
    Xt,Xv,yt,yv=train_test_split(X,y,test_size=.25,random_state=42,stratify=y)
    estimators={"Logistic Regression":LogisticRegression(max_iter=2000,class_weight="balanced"),
    "Decision Tree":DecisionTreeClassifier(max_depth=6,min_samples_leaf=5,class_weight="balanced",random_state=42),
    "Random Forest":RandomForestClassifier(n_estimators=250,min_samples_leaf=3,class_weight="balanced",random_state=42,n_jobs=-1)}
    models={}; rows=[]
    for name,est in estimators.items():
        pipe=Pipeline([("prep",prep),("model",est)]); pipe.fit(Xt,yt)
        pred=pipe.predict(Xv); prob=pipe.predict_proba(Xv)[:,1]
        rows.append({"Model":name,"Accuracy":accuracy_score(yv,pred),"Precision":precision_score(yv,pred,zero_division=0),
        "Recall":recall_score(yv,pred,zero_division=0),"F1-score":f1_score(yv,pred,zero_division=0),"ROC-AUC":roc_auc_score(yv,prob)})
        models[name]=pipe
    metrics=pd.DataFrame(rows).sort_values("ROC-AUC",ascending=False).reset_index(drop=True)
    best=metrics.iloc[0]["Model"]
    return {"metrics":metrics,"models":models,"best_name":best,"best_model":models[best],"X_test":Xv,"y_test":yv,
    "feature_columns":X.columns.tolist(),"positive_label":positive_value,"protected_col":protected_col,"data":data}
def predict_one(model, values):
    row=pd.DataFrame([values]); probability=float(model.predict_proba(row)[0,1])
    return probability>=.5,probability
def get_feature_importance(model,X,y):
    r=permutation_importance(model,X,y,n_repeats=8,random_state=42,scoring="roc_auc")
    return pd.DataFrame({"Feature":X.columns,"Importance":r.importances_mean}).sort_values("Importance",ascending=False)

def fairness_report(result):
    col = result["protected_col"]

    if not col:
        return None

    data = result["data"]
    y = result["y_test"]
    X_test = result["X_test"]

    # Align protected attribute values with the test-set indices
    groups = data.loc[y.index, col].copy()

    # Group individual ages into meaningful age bands
    if col.lower() == "age":
        age_values = pd.to_numeric(groups, errors="coerce")

        groups = pd.cut(
            age_values,
            bins=[-np.inf, 30, 45, 60, np.inf],
            labels=[
                "Under 30",
                "30-44",
                "45-59",
                "60 and above"
            ],
            right=False
        ).astype("string").fillna("Unknown")
    else:
        groups = groups.astype("string").fillna("Unknown")

    # Generate predictions
    pred = result["best_model"].predict(X_test)

    rows = []
    min_group_size = 5

    # Calculate metrics for each group
    for group in groups.unique():
        mask = (groups == group).values

        actual = y.values[mask]
        predicted = pred[mask]

        count = int(mask.sum())

        selection_rate = (
            float(predicted.mean()) if count > 0 else np.nan
        )

        positive_cases = actual == 1

        true_positive_rate = (
            float(predicted[positive_cases].mean())
            if positive_cases.sum() > 0
            else np.nan
        )

        rows.append({
            "Group": str(group),
            "Count": count,
            "Selection rate": selection_rate,
            "True positive rate": true_positive_rate
        })

    fairness_df = pd.DataFrame(rows)

    # Use sufficiently large groups for demographic parity
    eligible_groups = fairness_df[
        fairness_df["Count"] >= min_group_size
    ]

    # Demographic parity difference
    if len(eligible_groups) >= 2:
        dp_difference = float(
            eligible_groups["Selection rate"].max()
            - eligible_groups["Selection rate"].min()
        )
    else:
        dp_difference = np.nan

    # Equal opportunity / TPR difference
    valid_tpr = eligible_groups[
        eligible_groups["True positive rate"].notna()
    ]["True positive rate"]

    if len(valid_tpr) >= 2:
        tpr_difference = float(
            valid_tpr.max() - valid_tpr.min()
        )
    else:
        tpr_difference = np.nan

    return {
        "groups": fairness_df,
        "dp_difference": dp_difference,
        "tpr_difference": tpr_difference,
        "min_group_size": min_group_size
    }
