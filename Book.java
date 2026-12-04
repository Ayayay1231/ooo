//680610762 Nitittorn Sansri

public class Book {
    String title,author ;
    double price;

    public Book() {
        this("Unknown","Nobody",0.0);
    }

    //Parameter(s)
    public Book(String title, String au, double price) {
        this.title = title;
        this.author = au ;
        if (price >= 0) {
            this.price = price;
        }else {
            this.price = price * -1 ;
        }
    }

    public String getDetails() {
        return "Title: " + this.title + "\n" + "Author: " + this.author + "\n" +"Price: " + this.price + "\n";

    }

    public void updatePrice(double newPrice) {
        if(newPrice > 1000  || newPrice <= 0){
            System.out.println("Invalid Price!");
        }else {
            this.price = newPrice;
        }

    }
}


