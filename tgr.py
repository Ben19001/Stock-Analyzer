import numpy as np
import pandas as pd
import yfinance as yf
import math


class tgr:
    def __init__(self, ticker):
        self.ticker = ticker
        self.stock = yf.Ticker(f"{ticker}")
        self.income = self.stock.income_stmt
        self.balance = self.stock.balance_sheet
        self.cashflow = self.stock.cashflow 

    
    def find_tax_rate(self):
        tax_info = {}
        for col in self.income.columns[:4]:
            year = str(col)[:4]  # first 4 characters = year
            pretax = self.income.loc["Pretax Income"][col]
            tax = self.income.loc["Tax Provision"][col]
            tax_rate = tax / pretax
            print(f"Year: {year}, Tax Rate: {tax_rate:.2%}")
            tax_info[year] = tax_rate
        return tax_info

    def calculate_nopat(self, tax_rate_set):
        nopat_info = {}
        for col in self.income.columns[:4]:
            year = str(col)[:4]  # first 4 characters = year
            pretax = self.income.loc["EBIT"][col]
            tax_rate = tax_rate_set[year]
            nopat = pretax * (1 - tax_rate)
            print(f"Year: {year}, NOPAT: {nopat}")
            nopat_info[year] = nopat
        return nopat_info
    
    def calculate_reinvestment_rate(self, nopat_set, invested_capital_set):
        years = sorted(list(nopat_set.keys()))  # Sort ascending: ['2022', '2023', '2024', '2025']
        reinvestment_info = {}

        for i in range(1, len(years)):  # Start from 1 to have a previous year
            year = years[i]
            prev_year = years[i-1]

            net_investment = invested_capital_set[year] - invested_capital_set[prev_year]
            reinvestment_rate = net_investment / nopat_set[year] if nopat_set[year] != 0 else 0
            if(reinvestment_rate > 1):
                reinvestment_rate = 1
            if(reinvestment_rate < 0):
                reinvestment_rate = 0

            print(f"Year: {year}, Reinvestment Rate: {reinvestment_rate:.2%}")
            reinvestment_info[year] = reinvestment_rate

        return reinvestment_info

    
    def calculate_invested_capital(self):
        invested_capital_info = {}
        for col in self.balance.columns[:4]:  # Use balance columns for consistency
            year = str(col)[:4]  # First 4 characters = year
            total_assets = self.balance.loc["Total Assets"][col]
            cash_and_equivalents = self.balance.loc["Cash And Cash Equivalents"][col]
            short_term_investments = 0
            try:
                short_term_investments = self.balance.loc["Other Short Term Investments"][col]
                if short_term_investments is None or (isinstance(short_term_investments, float) and math.isnan(short_term_investments)):
                    short_term_investments = 0
            except:
                short_term_investments = 0
           
            # if(year == "2024"):
            #     print(f"Year: {year}, Total Assets: {total_assets}")
            #     print(f"Year: {year}, Cash And Cash Equivalents: {cash_and_equivalents}")
            #     print(f"Year: {year}, Short Term Investments: {short_term_investments}")
            invested_capital = total_assets - cash_and_equivalents - short_term_investments
            print(f"Year: {year}, Invested Capital: {invested_capital}")
            invested_capital_info[year] = invested_capital
        return invested_capital_info

    def calculate_roic(self, nopat_set, invested_capital_set):
        roic_info = {}
        for col in self.income.columns[:4]:
            year = str(col)[:4]  # first 4 characters = year
            nopat = nopat_set[year]
            invested_capital = invested_capital_set[year]
            roic = nopat / invested_capital
            print(f"Year: {year}, ROIC: {roic:.2%}")
            roic_info[year] = roic
        return roic_info
            
    #master function        
    def calculate_tgr(self):
        tax_rate_set = self.find_tax_rate()
        nopat_set = self.calculate_nopat(tax_rate_set)
        invested_capital_set = self.calculate_invested_capital()
        reinvestment_set = self.calculate_reinvestment_rate(nopat_set, invested_capital_set)       # dict: year -> reinvestment rate
        roic_set = self.calculate_roic(nopat_set, invested_capital_set)    # dict: year -> invested capital

        tgr_info = {}
        
        for year in reinvestment_set.keys():
            reinvestment_rate = reinvestment_set[year]
            roic = roic_set[year]
            tgr = reinvestment_rate * roic
            tgr_info[year] = tgr
            print(f"Year: {year}, TGR: {tgr:.2%}")

        # Compute average TGR across all years
        average_tgr = sum(tgr_info.values()) / len(tgr_info)
        print(f"\nAverage TGR: {average_tgr:.2%}")
        print("Income statement columns:", self.income.columns)
        print("Balance sheet columns:", self.balance.columns)
        

        return average_tgr

           
            
            