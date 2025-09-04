import numpy as np
import pandas as pd
import yfinance as yf


class dcf():
    def __init__(self, ticker, tgr, tax_rate):
        self.ticker = ticker
        self.stock = yf.Ticker(f"{ticker}")
        self.tgr = tgr
        self.income = self.stock.income_stmt
        self.balance = self.stock.balance_sheet
        self.cashflow = self.stock.cashflow  # annual cash flow statement (ttm in column 0)
        self.debt = self.stock.info["totalDebt"]
        self.MarketCap = self.stock.info["marketCap"]
        self.TaxRate = tax_rate
        self.interest = self.income.loc["Interest Expense"][0]
        # self.RiskFree = yf.Ticker(f"{args.RiskFree}").info["previousClose"] / 100
        riskfree_ticker = '^TNX'
        riskfree_data = yf.Ticker(riskfree_ticker).history(period='1d')
        self.RiskFree = riskfree_data['Close'].iloc[-1] / 100  # Convert % to decimal


        #self.MarketReturn = yf.Ticker(f"{args.MarketReturn}").info["threeYearAverageReturn"]
        self.MarketReturn = 0.1  # Example: 10% market return, or fetch from other source

        self.beta = self.stock.info["beta"]





    
    def calculateFCF(self):
        #print(self.balance.index.tolist())

        # Get operating income (EBIT)
        # EBIT = self.income.loc["Operating Income"].iloc[0]  # Might need .iloc[0] or check label

        # # Tax effect on EBIT
        # NOPAT = EBIT * (1 - self.TaxRate)  # Net Operating Profit After Tax

        # # Depreciation & Amortization (absolute value, assuming positive)
        # DA = abs(self.cashflow.loc["Depreciation And Amortization"].iloc[0])

        # # Capital Expenditures (absolute value)
        # CapEx = abs(self.cashflow.loc["Capital Expenditure"].iloc[0])

        # # Change in Net Working Capital (NWC)
        # # If you have working capital from balance sheet, calculate difference between years
        # # Example assuming 'Working Capital' is current assets - current liabilities:
        # current_assets = self.balance.loc["Current Assets"]
        # current_liabilities = self.balance.loc["Current Liabilities"]
        # NWC = current_assets - current_liabilities

        # # Change in NWC = NWC(t) - NWC(t-1)
        # change_in_nwc = NWC.iloc[0] - NWC.iloc[1]  # assuming columns ordered with latest first

        # FCF calculation
        fcf = self.cashflow.loc["Free Cash Flow"].iloc[0]
        #NOPAT + DA - CapEx - change_in_nwc


        print(f"FCF: {fcf}")

        return fcf  


    def calculateWACC(self):
        WeightofDebt = self.debt / (self.debt + self.MarketCap)
        WeightofEquity = self.MarketCap / (self.debt + self.MarketCap)
        CostofDebt = self.interest / self.debt
        CostofEquity = self.RiskFree + (self.beta * (self.MarketReturn - self.RiskFree))
        WACC = WeightofDebt * CostofDebt * (1 - self.TaxRate) + WeightofEquity * CostofEquity
        print(f"WACC: {WACC}")
        if(self.tgr > WACC):
            self.tgr = WACC * 0.9
        return WACC

    def calculateTerminalValue(self):
        fcf = self.calculateFCF()
        fcf_ten = fcf * (1 + self.tgr)**10
        WACC = self.calculateWACC()
        terminal_value = fcf_ten * (1 + self.tgr) / (WACC - self.tgr)
        return terminal_value
    
    def calculateDiscountedCashFlow(self):
        TV = self.calculateTerminalValue()
        WACC = self.calculateWACC()
        base_fcf = self.calculateFCF()
        projected_fcfs = [(base_fcf * (1 + self.tgr) ** year) for year in range(1, 11)]

        discounted_fcfs = [fcf / (1 + WACC) ** year for year, fcf in enumerate(projected_fcfs, start=1)]
        total_discounted_fcf = sum(discounted_fcfs)
        discounted_terminal_value = TV / (1 + WACC)**10
        enterprise_value = total_discounted_fcf + discounted_terminal_value
        return enterprise_value

    def calculateImpliedSharePrice(self):
        enterprise_value = self.calculateDiscountedCashFlow()
        adjusted_enterprise_value = enterprise_value - self.debt + self.stock.info["totalCash"]
        shares_outstanding = self.stock.info["sharesOutstanding"]
        implied_share_price = adjusted_enterprise_value / shares_outstanding
        print(f"Implied Share Price: {implied_share_price}")
        return implied_share_price

    def calculateMarginOfSafety(self):
        implied_share_price = self.calculateImpliedSharePrice()
        margin_of_safety = ((implied_share_price - self.stock.info["previousClose"]) / self.stock.info["previousClose"]) * 100
        print(f"Margin of Safety: {margin_of_safety:.2f}%")
        return margin_of_safety

    def calculateFCFVariance(self):
        fcf = self.calculateFCF()
        