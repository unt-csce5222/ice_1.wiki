#### Assignment 1 - CSCE 5222.
**Student Name: Naga Sumanth Vankadari**

#### Extract Autonomous Cars data, merge with article data and perform exploratory data analysis.

#### Github Links
* Repository - https://github.com/unt-csce5222/ice_1
* Wiki - https://github.com/unt-csce5222/ice_1/wiki

#### Steps
1. Using Google news API, get the news articles that has contents related to 'Autonomous Cars'
2. Merge the data with data provided in the article, replace 'tech' class with 'Autonomous Cars' from previous step.
3. Perform Exploratory Data Analysis on the resultant dataset from step 2.


```python
# import libraries

from GoogleNews import GoogleNews
from newspaper import Article
from newspaper import Config
import pandas as pd
import nltk
```


```python
# configuring browser

user_agent = 'Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/50.0.2661.102 Safari/537.36'
config = Config()
config.browser_user_agent = user_agent

```


```python
# searching the autonomous articles

googlenews=GoogleNews(start='01/01/2010',end='04/09/2021')
googlenews.search('Autonomous Cars')
result=googlenews.result()
df=pd.DataFrame(result)
```


```python
# fetching the articles 

for i in range(2,29):
    googlenews.getpage(i)
    result=googlenews.result()
    df=pd.DataFrame(result)
```


```python
# Get the dataframe info
df.info()
```

    <class 'pandas.core.frame.DataFrame'>
    RangeIndex: 280 entries, 0 to 279
    Data columns (total 7 columns):
     #   Column    Non-Null Count  Dtype         
    ---  ------    --------------  -----         
     0   title     280 non-null    object        
     1   media     280 non-null    object        
     2   date      280 non-null    object        
     3   datetime  280 non-null    datetime64[ns]
     4   desc      280 non-null    object        
     5   link      280 non-null    object        
     6   img       280 non-null    object        
    dtypes: datetime64[ns](1), object(6)
    memory usage: 15.4+ KB



```python
# getting the full article and storing in excel, whenever there is an issue accessing the article - log the index, ignore and continue.
lst = []
for ind in df.index:
    d={}
    article = Article(df['link'][ind],config=config)
    article.download()
    try:
        article.parse()
    except:
        print(ind)
        continue
    article.nlp()
    d['Date']=df['date'][ind]
    d['Media']=df['media'][ind]
    d['Title']=article.title
    d['Article']=article.text
    d['Summary']=article.summary
    lst.append(d)
news_df=pd.DataFrame(lst)
news_df.to_excel("articles.xlsx")
```

    117
    199
    211
    214
    227
    234
    241
    247
    257
    258
    269
    278



```python
news_df['Category'] = 'Autonomous Cars'
```


```python
news_df.head()
```




<div>
<style scoped>
    .dataframe tbody tr th:only-of-type {
        vertical-align: middle;
    }

    .dataframe tbody tr th {
        vertical-align: top;
    }

    .dataframe thead th {
        text-align: right;
    }
</style>
<table border="1" class="dataframe">
  <thead>
    <tr style="text-align: right;">
      <th></th>
      <th>Date</th>
      <th>Media</th>
      <th>Title</th>
      <th>Article</th>
      <th>Summary</th>
      <th>Category</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <th>0</th>
      <td>Mar 23, 2018</td>
      <td>The New York Times</td>
      <td>Uber’s Self-Driving Cars Were Struggling Befor...</td>
      <td>The Tempe Police Department said it was invest...</td>
      <td>We continue to assist investigators in any way...</td>
      <td>Autonomous Cars</td>
    </tr>
    <tr>
      <th>1</th>
      <td>th · Mar 20, 2018</td>
      <td>The Atlantic</td>
      <td>Self-Driving Cars Still Don't Know How to See</td>
      <td>On Sunday, the inevitable happened: An autonom...</td>
      <td>Cars don’t see wellAutonomous cars don’t track...</td>
      <td>Autonomous Cars</td>
    </tr>
    <tr>
      <th>2</th>
      <td>Mar 21, 2018</td>
      <td>Pew Research Center</td>
      <td>Americans had concerns about self-driving cars...</td>
      <td>Even before a driverless Uber vehicle struck a...</td>
      <td>The accident in Tempe, Arizona, was believed t...</td>
      <td>Autonomous Cars</td>
    </tr>
    <tr>
      <th>3</th>
      <td>Mar 19, 2018</td>
      <td>The New York Times</td>
      <td>How Driverless Cars See the World Around Them</td>
      <td>On Sunday night, a woman died after she was hi...</td>
      <td>On Sunday night, a woman died after she was hi...</td>
      <td>Autonomous Cars</td>
    </tr>
    <tr>
      <th>4</th>
      <td>th · Mar 19, 2018</td>
      <td>TechCrunch</td>
      <td>Here’s how Uber’s self-driving cars are suppos...</td>
      <td>A self-driving vehicle made by Uber has struck...</td>
      <td>Something unexpectedly entering the vehicle’s ...</td>
      <td>Autonomous Cars</td>
    </tr>
  </tbody>
</table>
</div>




```python
# read dataset from article

df_bbc = pd.read_csv('/Users/nvvankad/Documents/new_laptop/Personal/Masters/csce 5222 Feature Engineering/Latest-News-Classifier-master/0. Latest News Classifier/01. Dataset Creation/News_dataset.csv', sep=';')
```


```python
df_bbc.head()
```




<div>
<style scoped>
    .dataframe tbody tr th:only-of-type {
        vertical-align: middle;
    }

    .dataframe tbody tr th {
        vertical-align: top;
    }

    .dataframe thead th {
        text-align: right;
    }
</style>
<table border="1" class="dataframe">
  <thead>
    <tr style="text-align: right;">
      <th></th>
      <th>File_Name</th>
      <th>Content</th>
      <th>Category</th>
      <th>Complete_Filename</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <th>0</th>
      <td>001.txt</td>
      <td>Ad sales boost Time Warner profit\n\nQuarterly...</td>
      <td>business</td>
      <td>001.txt-business</td>
    </tr>
    <tr>
      <th>1</th>
      <td>002.txt</td>
      <td>Dollar gains on Greenspan speech\n\nThe dollar...</td>
      <td>business</td>
      <td>002.txt-business</td>
    </tr>
    <tr>
      <th>2</th>
      <td>003.txt</td>
      <td>Yukos unit buyer faces loan claim\n\nThe owner...</td>
      <td>business</td>
      <td>003.txt-business</td>
    </tr>
    <tr>
      <th>3</th>
      <td>004.txt</td>
      <td>High fuel prices hit BA's profits\n\nBritish A...</td>
      <td>business</td>
      <td>004.txt-business</td>
    </tr>
    <tr>
      <th>4</th>
      <td>005.txt</td>
      <td>Pernod takeover talk lifts Domecq\n\nShares in...</td>
      <td>business</td>
      <td>005.txt-business</td>
    </tr>
  </tbody>
</table>
</div>




```python
df_auto = news_df[['Article','Summary','Category']]
df_auto.rename(columns = {'Article':'Content'},inplace = True)
```

    /Users/nvvankad/Documents/new_laptop/Personal/Masters/csce 5222 Feature Engineering/ICE_Assignment1_NagaSumanthVankadari/ice1_assignment_venv/lib/python3.8/site-packages/pandas/core/frame.py:5034: SettingWithCopyWarning: 
    A value is trying to be set on a copy of a slice from a DataFrame
    
    See the caveats in the documentation: https://pandas.pydata.org/pandas-docs/stable/user_guide/indexing.html#returning-a-view-versus-a-copy
      return super().rename(



```python
df_auto.head()
```




<div>
<style scoped>
    .dataframe tbody tr th:only-of-type {
        vertical-align: middle;
    }

    .dataframe tbody tr th {
        vertical-align: top;
    }

    .dataframe thead th {
        text-align: right;
    }
</style>
<table border="1" class="dataframe">
  <thead>
    <tr style="text-align: right;">
      <th></th>
      <th>Content</th>
      <th>Summary</th>
      <th>Category</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <th>0</th>
      <td>The Tempe Police Department said it was invest...</td>
      <td>We continue to assist investigators in any way...</td>
      <td>Autonomous Cars</td>
    </tr>
    <tr>
      <th>1</th>
      <td>On Sunday, the inevitable happened: An autonom...</td>
      <td>Cars don’t see wellAutonomous cars don’t track...</td>
      <td>Autonomous Cars</td>
    </tr>
    <tr>
      <th>2</th>
      <td>Even before a driverless Uber vehicle struck a...</td>
      <td>The accident in Tempe, Arizona, was believed t...</td>
      <td>Autonomous Cars</td>
    </tr>
    <tr>
      <th>3</th>
      <td>On Sunday night, a woman died after she was hi...</td>
      <td>On Sunday night, a woman died after she was hi...</td>
      <td>Autonomous Cars</td>
    </tr>
    <tr>
      <th>4</th>
      <td>A self-driving vehicle made by Uber has struck...</td>
      <td>Something unexpectedly entering the vehicle’s ...</td>
      <td>Autonomous Cars</td>
    </tr>
  </tbody>
</table>
</div>




```python
# removing the tech category from article dataset
df_bbc = df_bbc[df_bbc['Category'] != 'tech'].reset_index(drop = True)
```


```python
# concatenating bbc with autonomous articles
frames = [df_auto,df_bbc]
df_final_data = pd.DataFrame(pd.concat(frames,ignore_index = True))
```


```python
df_final_data.to_excel("final_articles.xlsx")
```


```python
# saving the dataframe to csv
df_final_news = df_final_data.to_csv('/Users/nvvankad/Documents/new_laptop/Personal/Masters/csce 5222 Feature Engineering\extract_dataset.csv')
```



```python
import pandas as pd
import matplotlib.pyplot as plt
import pickle
import seaborn as sns
sns.set_style("whitegrid")
import altair as alt
alt.renderers.enable("notebook")

# Code for hiding seaborn warnings
import warnings
warnings.filterwarnings("ignore")
```


```python
df_path = "/Users/nvvankad/Documents/new_laptop/Personal/Masters/csce 5222 Feature Engineering/extract_dataset.csv"
df = pd.read_csv(df_path)
```


```python
df = df[['Content','Category']]
```


```python
df.head()
```




<div>
<style scoped>
    .dataframe tbody tr th:only-of-type {
        vertical-align: middle;
    }

    .dataframe tbody tr th {
        vertical-align: top;
    }

    .dataframe thead th {
        text-align: right;
    }
</style>
<table border="1" class="dataframe">
  <thead>
    <tr style="text-align: right;">
      <th></th>
      <th>Content</th>
      <th>Category</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <th>0</th>
      <td>The Tempe Police Department said it was invest...</td>
      <td>Autonomous Cars</td>
    </tr>
    <tr>
      <th>1</th>
      <td>On Sunday, the inevitable happened: An autonom...</td>
      <td>Autonomous Cars</td>
    </tr>
    <tr>
      <th>2</th>
      <td>Even before a driverless Uber vehicle struck a...</td>
      <td>Autonomous Cars</td>
    </tr>
    <tr>
      <th>3</th>
      <td>On Sunday night, a woman died after she was hi...</td>
      <td>Autonomous Cars</td>
    </tr>
    <tr>
      <th>4</th>
      <td>A self-driving vehicle made by Uber has struck...</td>
      <td>Autonomous Cars</td>
    </tr>
  </tbody>
</table>
</div>




```python
df_print = df.groupby(['Category']).count()

ax = df_print.plot(kind='bar', figsize=(10,6), color="indigo", fontsize=13);
ax.set_alpha(0.8)
ax.set_title("Barchart - Number of articles per Category", fontsize=22)
ax.set_ylabel("Number of Articles", fontsize=15);
plt.show()
```


    
![](https://github.com/unt-csce5222/ice_1/blob/main/images/output_4_0.png)
    



```python
print(df.count().Category)
```

    2091



```python
df_print
```




<div>
<style scoped>
    .dataframe tbody tr th:only-of-type {
        vertical-align: middle;
    }

    .dataframe tbody tr th {
        vertical-align: top;
    }

    .dataframe thead th {
        text-align: right;
    }
</style>
<table border="1" class="dataframe">
  <thead>
    <tr style="text-align: right;">
      <th></th>
      <th>Content</th>
    </tr>
    <tr>
      <th>Category</th>
      <th></th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <th>Autonomous Cars</th>
      <td>267</td>
    </tr>
    <tr>
      <th>business</th>
      <td>510</td>
    </tr>
    <tr>
      <th>entertainment</th>
      <td>386</td>
    </tr>
    <tr>
      <th>politics</th>
      <td>417</td>
    </tr>
    <tr>
      <th>sport</th>
      <td>511</td>
    </tr>
  </tbody>
</table>
</div>




```python

# loading dataset

df_path = "/Users/nvvankad/Documents/new_laptop/Personal/Masters/csce 5222 Feature Engineering/extract_dataset.csv"

df = pd.read_csv(df_path)

# Number of articles in each category

bars = alt.Chart(df).mark_bar(size=50).encode(
    x=alt.X("Category"),
    y=alt.Y("count():Q", axis=alt.Axis(title='Number of articles')),
    tooltip=[alt.Tooltip('count()', title='Number of articles'), 'Category'],
    color='Category'

)

text = bars.mark_text(
    align='center',
    baseline='bottom',
).encode(
    text='count()'
)

(bars + text).interactive().properties(
    height=300, 
    width=700,
    title = "Number of articles in each category",
)


```

![](https://github.com/unt-csce5222/ice_1/blob/main/images/output_5_0.png)
   





    




#### News length by category

* Definition of news length field. Although there are special characters in the text (\r, \n), it will be useful as an approximation


```python
df['News_length'] = df['Content'].str.len()
plt.figure(figsize=(12.8,6))
sns.distplot(df['News_length']).set_title('News length distribution');

```


    
![](https://github.com/unt-csce5222/ice_1/blob/main/images/output_9_0.png)
    



```python
df['News_length'].describe()

```




    count     2091.000000
    mean      2313.283596
    std       1744.760566
    min         75.000000
    25%       1376.500000
    50%       1882.000000
    75%       2807.000000
    max      25484.000000
    Name: News_length, dtype: float64




```python

quantile_95 = df['News_length'].quantile(0.95)
df_95 = df[df['News_length'] < quantile_95]
```


```python
plt.figure(figsize=(12.8,6))
sns.distplot(df_95['News_length']).set_title('News length distribution');
```


    
![](https://github.com/unt-csce5222/ice_1/blob/main/images/output_12_0.png)
    



```python
df_more10k = df[df['News_length'] > 10000]
len(df_more10k)
```




    15




```python
df_more10k['Content'].iloc[14]
```




    'Minimum wage increased to Â£5.05\n\nThe minimum wage will rise in October, benefiting more than 1m people, the government has announced.\n\nAdults must be paid at least Â£5.05 an hour, up from Â£4.85, while 18 to 21 year olds will be paid Â£4.25. The recommendations came from the Low Pay Commission which said the number of jobs had continued to grow since the minimum wage was introduced in 1999. Businesses wanted it frozen, warning more rises could damage competitiveness but the unions want a Â£6 rate.\n\nA further increase in the adult rate to Â£5.35 an hour is provisionally scheduled for October 2006. According to the commission, many businesses had found the last two significant increases in the minimum wage "challenging". "We have therefore recommended only a slight increase above average earnings, and concentrated it in the second year to allow business more time to absorb the impact," said chairman Adair Turner. The government says most of those on the minimum wage are women - with many working in cleaning, catering, shops and hairdressing.\n\nUnveiling the latest increase, Mr Blair said he wanted the minimum wage to become a "symbol of decency and fairness". "For too long, poverty pay capped the aspiration and prosperity of far too many hard-working families," he said. "Too often, people were told to make a choice between the indignity of unemployment or the humiliation of poverty pay." Chancellor Gordon Brown and Transport Secretary Alistair Darling promoted the news in Edinburgh, Wales Secretary Peter Hain and Welsh First Minister Rhodri Morgan in Cardiff and Northern Ireland Minister John Spellar in Belfast. The government has not accepted the commission\'s recommendation that 21-year-olds should be paid at the adult rate, but says it will look again at the rate later on. Mr Brown said: "We want to do nothing that can damage the employment opportunities for young people, particularly young people entering the labour market for the first time." The government has said it will look at tougher action against the small number of employers who consistently refuse to pay the minimum wage.\n\nThe national minimum wage is currently set at Â£4.85 per hour for those aged 22 and above, and at Â£4.10 for those aged 18 to 21. A Â£3 per hour minimum wage was introduced last October for 16 to 17-year-olds, but apprentices are exempt. The Trade Unions Congress welcomed the increase, but has called for a Â£6 minimum wage by next year. But the Confederation of British Industry (CBI) called for a "pause year" to assess the impact of the above inflation rise in the minimum wage in October. And David Frost, director of the British Chambers of Commerce, said: "The level of increase each year has increased by rates far outstripping the rates of inflation. "What employers are saying to us now is that it\'s at a level where it\'s starting to bite into the competitiveness of companies right across the country."\n\nThe Liberal Democrats\' economics spokesman Vincent Cable said he supported the move to raise the minimum wage. "It\'s not just good for the workers themselves but it lifts them out of benefits and therefore is good for the Exchequer too," he said. Conservative leader Michael Howard said he accepted the principle of the minimum wage and would not "seek to disturb" the increase. Speaking on BBC Radio 4\'s Woman\'s Hour, Mr Howard hinted the Tories might go into the general election with a promise to cancel income tax for the lowest-paid workers. "There are people on very low salaries, very low incomes indeed who really shouldn\'t be paying income tax," he said.\n\nIt would be better to decrease taxes on earnings below Â£12,000 a year, with say no tax on below Â£6,000. The losses in tax can be recouped by having a 50pc tax band for people making over Â£100,000. Our minimum wage is going to be effectively almost twice the US minimum wage, yet our economy per person is only 2/3rds of the US! Perhaps, we have to really starting questioning why some products cost 50-60% more here than they do in the US. This combined with the tax decreases would make the pounds the low-paid people do make go much further.\n\nIt\'s still not good enough! I got a part time Job at 16 when I was doing my A-levels in an attempt to get a little money saved for Uni. This was only 2 years ago and I was getting paid Â£2.75 an hour, and working as hard as any of the older staff, maybe it\'s about time 16 - 21 year olds got a fair wage!\n\nWe must remember that the minimum wage is only part of the picture and must not rise to a level that makes employing people unattractive and encourages businesses to send work and therefore jobs abroad. Still government and local councils employ staff via their contractors that pay at the minimum wage or very close to it. An easy way for the government to do as it preaches would be to insist on floor pay levels for all government workers and take tens of thousand of civil servants out of the social security system all together.\n\nAny increase is certainly welcome news. However for all those whining about the pressures of an increase in the minimum wage I would simply ask them: "Would you be happy to work for less than Â£5.05 an hour?". Thought not ... so then, don\'t expect others to either.\n\nI can\'t believe that so many of these comments are against the minimum wage! Also I personally take great offence at the insinuation that people earning minimum wage were lazy at school if everyone went to university then who would serve you in the supermarkets and clean up after you? It\'s about time that these hardworking people are rewarded with only what they deserve and have earned fair pay and a bit of respect wouldn\'t go a miss either. br /&gt;\n\nThis is good news. The minimum wage has put a sense of equality back into a worker\'s relationship with their employer. Wages are supposed to be a fair reflection of an employee\'s efforts. For too long wages were a point of exploitation - what could an employer get away with. In very simplistic terms this put a pressure to keep low-paid wages low. With the minimum wage this downward pressure is at least partly removed.\n\nIt is also interesting to read the comments from so called business leaders. They are the first to defend the rights and privileges of boards to award fat-cat salaries, bonuses and pension rights to the select few but they are the first to attack policies that are put in place to merely defend the rights of those that really make those fat cats purr!\n\nI feel there are both negatives and positives to the increase, on one hand some businesses will struggle to stay afloat but on the other hand in today world many young people can\'t afford to move out as property costs too much and only by earning more will they be able to get on in life. Its true many may get complacent but the minimum wage could be looked at as more of a stepping stone rather than a hand out.\n\nHere come the usual whines about how difficult it will be for businesses! We all remember Michael Howard\'s protestations that the minimum wage would cost a million jobs when it was introduced - funny how he\'s gone quiet on that one! Jobs have continued to increase since this humane legislation was brought in. I think if any job is worth doing then it\'s worth being paid a fair wage for, and Â£5.05 is hardly a fortune. If your business cannot pay its workers a decent wage then maybe it\'s not being run properly and if it folds, a better-run company will take over its duties and employ more people, so everybody wins except incompetent business owners!\n\nGreat keep at it Tony, I remember the despair of the 80s and the low wages employers got away with. At last we can make a difference to people and reward them for working. We can\'t afford not to pay a decent wage. It\'s not a jobs at any price economy, goodbye sweatshops hello decency.\n\nThe increase in minimum wage is a good thing. Living in the southwest where house prices and rent have increased hugely (like the rest of the country) over the past 5 years has made living for you average 18-21 years old very difficult. In the south west the increase in living costs have not been matched by an increase in pay, for example a job I did in Plymouth was underpaid to an equivalent worker in Exeter by 75p an hour. Hopefully the increase in the minimum wage will bring in to balance pay on a regional and national level, and in turn allow people like myself who do work hard, but might never earn a 6 figure salary the chance to branch out on our own.\n\nI work at a large Hospital where the contractors providing all ancillary services - domestic, catering & portering etc - pay the minimum wage of Â£4.85 as the basic rate. Someone has to do these unglamorous jobs and earn enough to live decently. How dare people suggest we are lazy or complacent for accepting these jobs and these wages? Who do they think will be carrying out these public service jobs if contractors are allowed to pay as little as their consciences allow?\n\nThis is definitely the right step in the right direction. It shows that this government cares for the low income earners as well. This is a million votes more. Good strategy isn\'t it?\n\nAlthough I would not deny people the minimum wage increase, its timing stinks. I am quite prepared for a raft of \'bribes\' to come from the government before the election and a raft of taxes afterwards, they are playing us for the fools they think we are.\n\nThis is extremely bad news for any business - whether they are small and medium enterprises or even large companies. By increasing overheads, for business, there will be an almost certain rise in costs to the consumer who while they openly welcome the idea of an increase in the minimum wage are the same people who still want to buy that shirt, or that pair of trainers for next to nothing. The extra cost this increase will bring, will only be reflected in the price of the goods we buy, which, in turn will only serve to discourage companies from setting-up business in the UK, or encourage those companies already based here to look elsewhere. The jubilation felt by "low-paid" workers here will soon give way to misery as they lose their jobs.\n\nThis will only lead to a reduction in jobs. Why have many of the call centre jobs gone to India. Blair say\'s the economy is "strong and stable economy" however consumer debt and the country\'s debt is at its highest and now they heap this onto businesses, that will have no choice but to cut the workforce.\n\nThe timing cannot be coincidental. This is blatant electioneering and should be exposed as such.\n\nAndrew in Derby complains that raising the minimum wage is \'blatant electioneering\'. I don\'t mind if it is. In our degraded democracy, elections are the one time when elites really have to worry about doing something concrete for the majority. My only complaint is the paltry figures being discussed. If my maths is right, a 35 hour week at Â£5.05 gives you an annual income just over Â£9,000 and raising it to Â£6 leaves it under Â£11,000. The unions should be putting the Government under pressure for much more. Businesses complaining might like to take a look at corporate pay, shareholder payouts and profits before wondering if paying a living wage is really a controlling factor in the viability of their firm.\n\nI am all for lifting the minimum wage of workers to a reasonable level, but we have to accept that with this will come competition from overseas workers. Also small businesses will have to be able to afford this manpower cost. We are already seeing a sweeping change in IT work being lost to India where people are paid much less. It is difficult for me to understand that only five years ago cheap labour abroad was classified as \'sweat shop\', but now we are told it is global competition. With our manufacturing industry in serious decline the country cannot be entirely service industries without something tangible to serve. There has to be something at the top of the food chain and that is manufacturing. The whole picture needs to be looked at.\n\nThis is great news, but that might be because I work for minimum wage. Seems a good idea and will hopefully be an incentive to those who live to claim to actually get a job. When you can "earn" more from claiming than you can from work, there is no incentive. Perhaps a step in the right direction.\n\nIf the TUC get their way a very large number of SMEs will have to close - this will put more people out of work. How then will the government fudge the unemployment figures! The government know it is not big business that keeps the economy going but the SMEs but we always get overlooked, they will only take notice if these large corporations close and move to other countries, after all they are predominantly owned by foreign companies. We are a specialist company but with these increases have already had an effect on us and we have lost work another one will close us.\n\nWhile I\'m delighted for those on low pay that this increase is being put forward, I am extremely concerned at the implications for small businesses. As an employee for a small nursery, I know this increase will cause great hardship for my employer, who has been unable to increase salaries for higher paid employees because of last October\'s increase for the lower paid employees - who were originally being paid slightly above the minimum but are now on the minimum. This latest increase of 20p an hour will cause even more financial hardship. If the rate rises to Â£6 then I can foresee many small businesses having to pay off employees.\n\nThe increase in minimum wage will have a serious effect on my business. Although we pay above the minimum level we will have to increase our pay rates to maintain the differential. The raise is well above inflation and without significant increases in sales, it will mean that I will not be taking on a new member of staff as planned and I will be looking to reduce the total hours worked by the other members of staff, overtime being the first to go.\n\nI currently employ 42 staff whose wages mirror the national minimum wage. Increases above inflation are fine but all of my business is conducted with local authorities who will not accept above inflation rises in my service delivery. 80% of my costs are labour. The other aspect that is always hidden is that the thresholds for tax credits do not move in line with these increases so that all that happens is that employees tax credit support is reduced by the amount of the increase, thereby saving the government money but increasing the financial burden on small to medium businesses\n\nIt is very good that the government has decided to increase the minimum wage - this should hopefully motivate people to undertake the "lower status" jobs.\n\nI know about this great idea - don\'t bother getting qualifications, laze about at school, no need to do anything other than attend so your parents don\'t get fined because remember, when you do eventually start working, doesn\'t matter how lazy you are, you\'ll be guaranteed a decent wage. The ones who suffer are the employers.\n\nI hope that if industry and business have to pay this new rate that Mr Blair and Mr Brown will increase tax allowances and raise national insurance thresholds so that the treasury won\'t take some of this increase off the people they say they are helping, or is this just another form of stealth tax on business through the back door?\n\nI don\'t believe in the minimum wage at all! I think jobs should create their own wage value and that if people want higher wages they should earn them. Now, before everyone thinks that I am some "rich-kid", I can assure you I am not. I came from a very much working class background and started work 20 years ago on a Youth Opportunity Program earning Â£25 per week. I worked hard, went to college part time, got my A-levels and degree & bettered myself. I now earn a 6 figure salary. I did that through hard work and getting off my backside. A minimum wage just makes people complacent.\n\nTo Ashley, of Swindon: when you earned Â£25 per week, it was worth something. These days that Â£25 would need to be near to Â£60 to have the equivalent buying power. I might add, that thanks to successive governments holding down the tax allowance threshold below inflation, people earning the minimum wage are paying taxes that they never would have done 10 years ago at equivalent wages. "In my day" type arguments are a view that belong in the \'your day\' - 20 years ago!\n\nAs a graduate working for minimum wage, I welcome any increase of pay I can get. I disagree with Ashley, Swindon saying I have to work harder to get more pay. I have my GCSE\'s A-Levels and A degree and have chosen to work for a small business that can\'t afford the wages I should be getting, I should be on at least 3x what I\'m getting but they can\'t afford it. We all work hard but the money is just not there. But on the plus side I love my job and wouldn\'t change it just to get more pay.\n\nAs an employer of staff in several shops the last rise in the minimum wage cost my company an additional Â£5000 per year. These next rises will cost me more. I have to get the money from somewhere so pass it on to customers. So no one really wins in the end.\n\nIn answer to Emma from Sleaford regarding no one really wins in the end... on the contrary Mr Blair wins - he wins because he obviously has announced this to be a vote winner and his treasury wins because as an employer you will know that the amount of tax and national insurance that the government will receive from all the minimum wage increases will rise and of course not only will be paying out higher wages but as an employer higher Employer NI Contributions as well. If the minimum wage increases again and if it hits anywhere near the Â£6.00 mark there will be 12 more people on the employment line and one more small business going bankrupt - namely mine. Think of us employers as well Mr Blair, we are not all big corporations earning millions.\n\nAll workers should be entitled to a fair day\'s pay for a fair day\'s work. How many people on the minimum wage have any hope of obtaining a mortgage or saving towards retirement?\n\nIt is good news for many Asians living in UK. Students who do odd jobs can increase their income and can help there family in their home country. I thank Mr. Blair and his government for increase in the national minimum wage.'



##### Boxplot


```python
plt.figure(figsize=(12.8,6))
sns.boxplot(data=df, x='Category', y='News_length', width=.5);
```


    
![](https://github.com/unt-csce5222/ice_1/blob/main/images/output_16_0.png)
    


#### Now, let's remove the larger documents for better comprehension:



```python
plt.figure(figsize=(12.8,6))
sns.boxplot(data=df_95, x='Category', y='News_length');
```


    
![](https://github.com/unt-csce5222/ice_1/blob/main/images/output_18_0.png)
    


We can see that, although the length distribution is different for every category, the difference is not too big. If we had way too different lengths between categories we would have a problem since the feature creation process may take into account counts of words. However, when creating the features with TF-IDF scoring, we will normalize the features just to avoid this.

At this point, we cannot do further Exploratory Data Analysis. We'll turn onto the Feature Engineering section.

We'll save the dataset:


```python
with open('News_dataset.pickle', 'wb') as output:
    pickle.dump(df, output)
```


```python

```


#### References
* Article - https://towardsdatascience.com/text-classification-in-python-dd95d264c802
* Extract news articles using Google API - https://medium.com/analytics-vidhya/googlenews-api-live-news-from-google-news-using-python-b50272f0a8f0