public class Patient {
    private int id;
    private String name;
    private int birthYear;
    private double height;
    private double weight;

    public Patient(int id,String name, int birthYear,double height, double weight){
    this.id = id ;
    this.name = name ;
    if(birthYear < 1900 || birthYear >2026){
        this.birthYear= 2026;
    }else {
        this.birthYear = birthYear ;
    }
    if (height < 300 && height > 30){
        this.height = height;
    }else{
        this.height = 145 ;
    }
    if (weight > 0.5 && weight < 500){
        this.weight = weight;

    }else {
        this.weight = 45 ;
    }


    }
    public int getID(){
    return this.id ;
    }
    public String getName(){
        return this.name;
    }
    public int getBirthYear(){
        return this.birthYear;
    }
    public double getHeight(){
        return this.height;
    }
    public double getWeight(){
        return this.weight;
    }

    public int getAge(int currentYear) {
        // TODO: Validate that currentYear is NOT less than publicationYear.
       // int age ;
        if (currentYear >= 2026){
            return currentYear - this.birthYear ;
        }else {
            return  -1 ;
        }
        // If valid, calculate and return the age.
        // If invalid, return -1 (do not use System.out.println).
    }

    public String getDetails(int currentYear) {
        return "Patient Name: " + name + "\n" +
                "Patient Age: " + getAge(currentYear) + "\n" +
                "Patient Height (cm): " + height + "\n" +
                "Patient Weight (kg): " + weight;
    }
}

