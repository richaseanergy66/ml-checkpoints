def add_engineered_features(data):
    """Row-wise engineered features. Uses only within-row values, so it's leak-safe
    and applied identically at train time and serving time."""
    data = data.copy()
    data["LoanToIncome"]       = data["LoanAmount"] / data["Income"]
    data["LoanAmountPerMonth"] = data["LoanAmount"] / data["LoanTerm"]
    data["TotalDebtBurden"]    = data["LoanToIncome"] * data["InterestRate"]
    data["IncomePerCreditLine"] = data["Income"] / data["NumCreditLines"]
    return data
