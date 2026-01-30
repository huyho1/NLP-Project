# NLP Final Project Code

Huy Ho

---
## Workflow Summary:

### Preprocessing:
1. **retrieve_data.py:** Retrieves every Reddit post from these subreddits:
   - r/wallstreetbets, r/investing, r/stocks, r/personalfinance, r/trading
   - r/stockmarket, r/tradingreligion, r/asktrading, r/bulltrader, r/finance
   - r/stocktrader, r/wealthify, r/investoradvice, r/daytrading
   - **Output:** `filtered_reddit.csv`

2. **company_list.csv** Scraped from Wikipedia a comprehensive list of companies that were in the S&P500 at any time from Jan-2011 to Feb-2016.
   
3. **wikipediaScraper.py**  
   For each company in `company_list.csv`, this script:
   
   1. Looks up the company each year ranging from 2012-2016
   2. For each year, fetches the company’s Wikipedia page *as of that date*.
   3. Extracts structured fields from the infobox and page body:
      - `ticker`
      - `name`
      - `aliases` 
      - `industry`
      - `founders`
      - `key_people`
      - `subsidiaries`
      - `products`
      - `last_updated`
   4. Merges all collected data into a .json with relevant data

   **Output:** `companyinfo.json`

4. **wikipediaFilterer.py**
   Helper for wikipediaScraper.py to ensure it only scrapes relevant companies from `company_list.csv`. 

5. **stock_price.py:** This script uses company_list.csv to get the stock prices for all the companies. 
   - There were companies that had IPOs, delistings or mergers from 2012-2016 causing some of the data retrieval to raise errors or be blanks. 
   - As a result, we removed some companies from company_list.csv, and created a unusable_stocks.csv to filter out companies without valid data.
   - The output has all the stock price data from Jan-2012 to Mar-2016 in the new company_list.csv.
   - **Output:** `stock_prices.csv`, `unusable_stocks.csv`

6. **company_posts.py:** This script uses 3 files, filtered_reddit.csv, companyinfo.json and unusable_stocks.csv to do the following:
   - For each company in companyinfo.json, check if it is in unusable_stocks.csv. If it is, skip the ticker and move on.
   - If it is not, using the keywords from the company, it will further filter out the reddit posts and output it to a csv file in a folder with the ticker name.
   - During this process, it is also counting the amount of rows each companies' final csv file will have and it is outputting it into a separate file
   **Output:** `companies folder`, `company_post_counts`

7. The rest of methodology is highlighted in the report.
