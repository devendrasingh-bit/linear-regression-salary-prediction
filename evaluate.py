"""AI-assisted evaluation companion to Devendra Singh's original notebook."""
from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split

ROOT = Path(__file__).resolve().parent
CASES = [
    ("synthetic_cgpa_package_data.csv", "cgpa", "package", .20, 42),
    ("linear_regression_data.csv", "Experience", "Salary", .25, 7),
]

def evaluate(case, panels):
    filename, feature, target, fraction, seed = case
    df = pd.read_csv(ROOT / filename)
    assert list(df.columns) == [feature, target] and np.isfinite(df.to_numpy()).all()
    train, test = train_test_split(df, test_size=fraction, random_state=seed)
    x_train, x_test = train[[feature]], test[[feature]]
    y_train, y_test = train[target], test[target]
    model = LinearRegression().fit(x_train, y_train)
    predicted = model.predict(x_test)
    baseline = np.full(len(test), y_train.mean())
    mse = mean_squared_error(y_test, predicted)
    print(filename, 'duplicate rows:', df.duplicated().sum(),
          'exact pairs across splits:', len(train.merge(test)))
    print('Slope, intercept:', model.coef_[0], model.intercept_)
    result = dict(target=target, train=len(train), test=len(test),
                  train_R2=model.score(x_train, y_train), test_R2=r2_score(y_test, predicted),
                  MAE=mean_absolute_error(y_test, predicted), MSE=mse,
                  RMSE=np.sqrt(mse), baseline_MAE=mean_absolute_error(y_test, baseline))
    ax, err = panels
    ax.scatter(train[feature], y_train, s=19, color='#90a9bf', alpha=.65, label='Training')
    ax.scatter(test[feature], y_test, s=25, color='#00796f', label='Test')
    grid = pd.DataFrame({feature: np.linspace(train[feature].min(), train[feature].max(), 100)})
    ax.plot(grid[feature], model.predict(grid), color='#c95114', lw=2.3, label='Fitted line')
    ax.set_ylabel(target.capitalize())
    ax.set_title(f"Fit   /   Test R² {result['test_R2']:.3f}", loc='left', weight='bold')
    err.axhline(0, color='#526477', lw=1.2)
    err.scatter(test[feature], y_test-predicted, s=27, color='#00796f', alpha=.8)
    err.set_title(f"Test errors   /   MAE {result['MAE']:,.2f}", loc='left', weight='bold')
    err.set_ylabel('Actual − predicted')
    for panel in panels:
        panel.set_xlabel('CGPA' if feature=='cgpa' else feature)
        panel.grid(axis='y', color='#dde5ec')
        panel.set_axisbelow(True)
        panel.spines[['top','right','left','bottom']].set_visible(False)
        panel.tick_params(length=0, pad=6)
        if target == 'Salary':
            panel.yaxis.set_major_formatter('{x:,.0f}')
            panel.set_xticks([1, 5, 10, 15, 20])
    return result

def main():
    plt.rcParams.update({'text.color':'#163450','axes.labelcolor':'#163450',
                         'xtick.color':'#42586b','ytick.color':'#42586b','font.size':11})
    fig, axes = plt.subplots(2, 2, figsize=(12,8.5))
    rows = [evaluate(case, panels) for case, panels in zip(CASES, axes)]
    fig.subplots_adjust(left=.10, right=.97, top=.85, bottom=.12, wspace=.32, hspace=.55)
    fig.text(.04,.94,'Two one-feature regression models',size=21, weight='bold')
    fig.legend(*axes[0,0].get_legend_handles_labels(),loc='upper right',
               bbox_to_anchor=(.98,.982), ncol=3, frameon=False)
    fig.text(.04,.028,'Positive errors mean the model predicted too low. Each target uses its own dataset units.',color='#42586b')
    fig.savefig(ROOT/'regression-results.png', dpi=155)
    plt.close(fig)
    scores = pd.DataFrame(rows)
    print(scores.to_string(index=False))
    scores.to_csv(ROOT/'metrics.csv',index=False)

if __name__ == '__main__':
    main()
