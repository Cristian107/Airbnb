%let project_dir=/home/u64516619/Proiect_Pachete;
%let out_dir=&project_dir/outputs;

filename antcsv "&project_dir/sas_antwerp.csv";
filename barcsv "&project_dir/sas_barcelona.csv";

%put NOTE: sas_antwerp.csv exista? %sysfunc(fexist(antcsv));
%put NOTE: sas_barcelona.csv exista? %sysfunc(fexist(barcsv));
proc import datafile=antcsv
    out=work.antwerp_raw
    dbms=csv
    replace;
    guessingrows=max;
run;

proc import datafile=barcsv
    out=work.barcelona_raw
    dbms=csv
    replace;
    guessingrows=max;
run;


/* 2. Formate definite de utilizator */
proc format;
    value $roomfmt
        "Entire home/apt" = "Locuinta intreaga"
        "Private room"    = "Camera privata"
        "Hotel room"      = "Camera hotel"
        "Shared room"     = "Camera partajata"
        other             = "Alt tip";
    value ratingfmt
        low - <4.30 = "Rating scazut"
        4.30 - <4.70 = "Rating mediu"
        4.70 - <4.90 = "Rating bun"
        4.90 - high = "Rating excelent";
    value pricefmt
        low - <75 = "Buget"
        75 - <150 = "Mediu"
        150 - <300 = "Premium"
        300 - high = "Lux";
run;

/* 3-5. Standardizare, valori lipsa, conditii si functii SAS */
data work.antwerp_clean;
    length city $20 listing_segment $25 price_segment $20 name $500
           neighbourhood_cleansed $120 room_type $40;
    set work.antwerp_raw;
    city = "Antwerp";
    keep city id name neighbourhood_cleansed room_type accommodates bathrooms bedrooms beds
         availability_365 number_of_reviews rating_filled review_mean price_num log_price
         response_pct acceptance_pct superhost instant_bookable_num amenities_count
         listing_segment price_segment high_rating;

    price_num = input(compress(price, "$,"), best32.);
    response_pct = input(compress(host_response_rate, "%"), best32.);
    acceptance_pct = input(compress(host_acceptance_rate, "%"), best32.);
    superhost = (host_is_superhost = "t");
    instant_bookable_num = (instant_bookable = "t");
    amenities_count = countc(amenities, ",") + (not missing(amenities));

    array review_scores[6]
        review_scores_rating
        review_scores_accuracy
        review_scores_cleanliness
        review_scores_checkin
        review_scores_communication
        review_scores_location;
    review_mean = mean(of review_scores[*]);

    if missing(review_scores_rating) then rating_filled = review_mean;
    else rating_filled = review_scores_rating;
    high_rating = (rating_filled >= 4.8);

    if missing(bathrooms) then bathrooms = 1;
    if missing(bedrooms) then bedrooms = 1;
    if missing(beds) then beds = bedrooms;

    if price_num > 0 then log_price = log(price_num);
    price_segment = put(price_num, pricefmt.);
    if accommodates >= 6 then listing_segment = "Capacitate mare";
    else if room_type = "Entire home/apt" then listing_segment = "Locuinta intreaga";
    else listing_segment = "Camera/alta oferta";

    format room_type $roomfmt. rating_filled ratingfmt.;
run;

data work.barcelona_clean;
    length city $20 listing_segment $25 price_segment $20 name $500
           neighbourhood_cleansed $120 room_type $40;
    set work.barcelona_raw;
    city = "Barcelona";
    keep city id name neighbourhood_cleansed room_type accommodates bathrooms bedrooms beds
         availability_365 number_of_reviews rating_filled review_mean price_num log_price
         response_pct acceptance_pct superhost instant_bookable_num amenities_count
         listing_segment price_segment high_rating;

    price_num = .;
    price_segment = "Pret lipsa";
    response_pct = input(compress(host_response_rate, "%"), best32.);
    acceptance_pct = input(compress(host_acceptance_rate, "%"), best32.);
    superhost = (host_is_superhost = "t");
    instant_bookable_num = (instant_bookable = "t");
   amenities_count = countw(amenities, "|") + (not missing(amenities));

    array review_scores[6]
        review_scores_rating
        review_scores_accuracy
        review_scores_cleanliness
        review_scores_checkin
        review_scores_communication
        review_scores_location;
    review_mean = mean(of review_scores[*]);

    if missing(review_scores_rating) then rating_filled = review_mean;
    else rating_filled = review_scores_rating;
    high_rating = (rating_filled >= 4.8);

    if missing(bathrooms) then bathrooms = 1;
    if missing(bedrooms) then bedrooms = 1;
    if missing(beds) then beds = bedrooms;

    if accommodates >= 6 then listing_segment = "Capacitate mare";
    else if room_type = "Entire home/apt" then listing_segment = "Locuinta intreaga";
    else listing_segment = "Camera/alta oferta";

    format room_type $roomfmt. rating_filled ratingfmt.;
run;

/* 6. Combinarea seturilor de date */
data work.airbnb_all;
    set work.antwerp_clean work.barcelona_clean;
run;

/* 4. Subseturi de date */
data work.airbnb_priced work.airbnb_high_rating work.airbnb_family;
    set work.airbnb_all;
    if price_num > 0 then output work.airbnb_priced;
    if rating_filled >= 4.8 and number_of_reviews >= 5 then output work.airbnb_high_rating;
    if accommodates >= 4 and room_type = "Entire home/apt" then output work.airbnb_family;
run;

/* 6. PROC SQL pentru agregari si join logic */
proc sql;
    create table work.city_room_summary as
    select city,
           room_type,
           count(*) as listings,
           mean(rating_filled) as avg_rating format=8.2,
           median(price_num) as median_price format=8.2,
           mean(availability_365) as avg_availability format=8.2,
           mean(superhost) * 100 as superhost_rate format=8.2
    from work.airbnb_all
    group by city, room_type;

    create table work.neighbourhood_summary as
    select city,
           neighbourhood_cleansed,
           count(*) as listings,
           mean(rating_filled) as avg_rating format=8.2,
           median(price_num) as median_price format=8.2,
           mean(availability_365) as avg_availability format=8.2
    from work.airbnb_all
    group by city, neighbourhood_cleansed
    having calculated listings >= 20
    order by city, calculated listings desc;
quit;

/* 8. Proceduri pentru raportare */
title "Primele 20 de inregistrari Airbnb standardizate";
proc print data=work.airbnb_all(obs=20);
    var city id name neighbourhood_cleansed room_type accommodates price_num rating_filled availability_365;
run;

title "Raport pe oras si tip de camera";
proc report data=work.city_room_summary nowd;
    columns city room_type listings avg_rating median_price avg_availability superhost_rate;
    define city / group "Oras";
    define room_type / group "Tip camera";
    define listings / analysis sum "Anunturi";
    define avg_rating / analysis mean "Rating mediu";
    define median_price / analysis median "Pret median";
    define avg_availability / analysis mean "Disponibilitate medie";
    define superhost_rate / analysis mean "% Superhost";
run;

title "Tabulare dupa oras, tip camera si segment de rating";
proc tabulate data=work.airbnb_all;
    class city room_type rating_filled;
    table city * room_type, rating_filled * n;
    format room_type $roomfmt. rating_filled ratingfmt.;
run;

/* 9. Proceduri statistice */
title "Statistici descriptive";
proc means data=work.airbnb_all n mean median std min max maxdec=2;
    class city room_type;
    var accommodates bathrooms bedrooms beds availability_365 number_of_reviews rating_filled amenities_count price_num;
run;

title "Frecvente pentru tipurile de camera si superhost";
proc freq data=work.airbnb_all;
    tables city*room_type city*superhost / norow nocol nopercent;
    format room_type $roomfmt.;
run;

title "Corelatii pe anunturile cu pret observat";
proc corr data=work.airbnb_priced;
    var price_num accommodates bathrooms bedrooms beds availability_365 number_of_reviews rating_filled amenities_count;
run;

title "Regresie multipla pentru pretul Airbnb";
proc reg data=work.airbnb_priced;
    model log_price = accommodates bathrooms bedrooms beds availability_365 number_of_reviews rating_filled amenities_count superhost instant_bookable_num;
run;
quit;

title "Regresie logistica pentru rating ridicat";
proc logistic data=work.airbnb_all descending;
    class city room_type / param=ref;
    model high_rating = accommodates bathrooms bedrooms beds availability_365 number_of_reviews amenities_count superhost instant_bookable_num city room_type;
    where not missing(rating_filled);
run;

/* 10. Grafice */
title "Numar de anunturi pe oras si tip camera";
proc sgplot data=work.airbnb_all;
    vbar room_type / group=city groupdisplay=cluster;
    xaxis label="Tip camera";
    yaxis label="Numar anunturi";
    format room_type $roomfmt.;
run;

title "Relatia dintre capacitate si pret pentru Antwerp";
proc sgplot data=work.airbnb_priced;
    scatter x=accommodates y=price_num / group=room_type transparency=0.35;
    xaxis label="Capacitate";
    yaxis label="Pret/noapte";
    format room_type $roomfmt.;
run;

title "Distributia disponibilitatii anuale";
proc sgplot data=work.airbnb_all;
    histogram availability_365 / group=city transparency=0.4;
    density availability_365 / group=city;
    xaxis label="Zile disponibile intr-un an";
run;

/* 11. Clusterizare SAS ML */
title "Clusterizare FASTCLUS pe caracteristici turistice";
proc fastclus data=work.airbnb_all maxclusters=4 maxiter=50 out=work.airbnb_clusters;
    var accommodates bathrooms bedrooms beds availability_365 number_of_reviews rating_filled amenities_count;
    where not missing(rating_filled);
run;

proc sql;
    create table work.cluster_profile as
    select cluster,
           count(*) as listings,
           mean(rating_filled) as avg_rating format=8.2,
           mean(availability_365) as avg_availability format=8.2,
           mean(accommodates) as avg_accommodates format=8.2,
           mean(amenities_count) as avg_amenities format=8.2
    from work.airbnb_clusters
    group by cluster;
quit;

title "Profilul clusterelor";
proc print data=work.cluster_profile;
run;

ods graphics off;
title;
